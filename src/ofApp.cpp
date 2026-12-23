#include "ofApp.h"

// What I want
//   1. Convert the webcam frame to grayscale.
//   2. For every target that is currently TRACKED, follow its inlier points
//      with pyramidal Lucas-Kanade optical flow and re-fit a homography.
//   3. If a target is NOT tracked (or tracking failed), DETECT it:
//      ORB keypoints/descriptors on the frame -> brute-force Hamming kNN
//      matching against the target -> Lowe ratio test -> RANSAC homography.
//   4. Project the target's 4 corners with the homography, smooth them, and
//      warp the video frame onto that quadrilateral with a textured mesh.


void ofApp::setup() {
	ofSetWindowTitle("AR Video Tracker - road / bridge");
	ofSetFrameRate(60);
	ofSetVerticalSync(true);
	ofBackground(0);

	cam.setDesiredFrameRate(30);
	cam.setup(camW, camH);
	camW = cam.getWidth();
	camH = cam.getHeight();
	ofSetWindowShape(camW, camH);

	
	orbTarget = cv::ORB::create(1000, 1.2f, 8);
	orbFrame = cv::ORB::create(1500, 1.2f, 8);

	setupTarget(targets[0], "road.png", "road.mp4");
	setupTarget(targets[1], "bridge.png", "bridge.mp4");
}

void ofApp::setupTarget(Target & t, const std::string & imageFile, const std::string & videoFile) {
	t.name = ofFilePath::removeExt(imageFile);

	if (!t.image.load(imageFile)) {
		ofLogError() << "Could not load " << imageFile << " - put it in bin/data/";
		return;
	}
	t.gray = toGray(ofxCv::toCv(t.image.getPixels())).clone();
	orbTarget->detectAndCompute(t.gray, cv::noArray(), t.keypoints, t.descriptors);
	ofLogNotice() << t.name << ": " << t.keypoints.size() << " ORB keypoints";

	float w = t.gray.cols, h = t.gray.rows;
	t.corners = { { 0, 0 }, { w, 0 }, { w, h }, { 0, h } };

	if (t.video.load(videoFile)) {
		t.video.setLoopState(OF_LOOP_NORMAL);
		t.video.setVolume(muted ? 0.0f : 1.0f);
		t.video.play();
		t.video.setPaused(true);
	} else {
		ofLogError() << "Could not load " << videoFile << " - put it in bin/data/";
	}
}

cv::Mat ofApp::toGray(const cv::Mat & src) {
	cv::Mat g;
	if (src.channels() == 3)
		cv::cvtColor(src, g, cv::COLOR_RGB2GRAY);
	else if (src.channels() == 4)
		cv::cvtColor(src, g, cv::COLOR_RGBA2GRAY);
	else
		g = src.clone();
	return g;
}

void ofApp::update() {
	cam.update();

	if (cam.isFrameNew()) {
		gray = toGray(ofxCv::toCv(cam.getPixels()));
		frameFeaturesReady = false; 

		for (auto & t : targets)
			processTarget(t);

		prevGray = gray.clone();
	}

	for (auto & t : targets) {
		if (!t.video.isLoaded()) continue;
	
		if (t.visible && t.video.isPaused())
			t.video.setPaused(false);
		else if (!t.visible && !t.video.isPaused())
			t.video.setPaused(true);
		t.video.update();
		if (!t.meshReady && t.video.getWidth() > 0) buildMesh(t);
	}
}


void ofApp::processTarget(Target & t) {
	if (t.descriptors.empty()) return;

	bool ok = false;
	if (t.tracking) ok = trackTarget(t);
	if (!ok) {
		t.tracking = false;
		computeFrameFeatures();
		ok = detectTarget(t);
	}

	if (ok) {
		t.lostFrames = 0;
		t.visible = true;
		updatePose(t);
	} else {
		t.lostFrames++;
		if (t.lostFrames > holdFrames) {
			t.visible = false;
			t.hasPose = false;
		}
	}
}

void ofApp::computeFrameFeatures() {
	if (frameFeaturesReady) return;
	orbFrame->detectAndCompute(gray, cv::noArray(), frameKeypoints, frameDescriptors);
	frameFeaturesReady = true;
}


bool ofApp::detectTarget(Target & t) {
	if (frameDescriptors.empty() || frameKeypoints.size() < 2) return false;

	std::vector<std::vector<cv::DMatch>> knn;
	matcher.knnMatch(t.descriptors, frameDescriptors, knn, 2);

	std::vector<cv::Point2f> src, dst;
	for (auto & m : knn) {
		if (m.size() == 2 && m[0].distance < ratioThresh * m[1].distance) {
			src.push_back(t.keypoints[m[0].queryIdx].pt);
			dst.push_back(frameKeypoints[m[0].trainIdx].pt);
		}
	}
	if ((int)src.size() < minGoodMatches) return false;

	std::vector<uchar> mask;
	cv::Mat H = cv::findHomography(src, dst, cv::RANSAC, 5.0, mask);
	if (H.empty()) return false;

	std::vector<cv::Point2f> inRef, inCur;
	for (size_t i = 0; i < mask.size(); i++) {
		if (mask[i]) {
			inRef.push_back(src[i]);
			inCur.push_back(dst[i]);
		}
	}
	if ((int)inRef.size() < minInliers) return false;

	std::vector<cv::Point2f> q;
	cv::perspectiveTransform(t.corners, q, H);
	if (!isValidQuad(q)) return false;

	t.H = H;
	t.refPts = inRef;
	t.curPts = inCur;
	t.detectedPointCount = (int)inRef.size();
	t.tracking = true;
	return true;
}


bool ofApp::trackTarget(Target & t) {
	if (prevGray.empty() || t.curPts.empty()) return false;

	std::vector<cv::Point2f> next;
	std::vector<uchar> status;
	std::vector<float> err;
	cv::calcOpticalFlowPyrLK(prevGray, gray, t.curPts, next, status, err,
		cv::Size(21, 21), 3);

	std::vector<cv::Point2f> ref, cur;
	for (size_t i = 0; i < status.size(); i++) {
		if (status[i]) {
			ref.push_back(t.refPts[i]);
			cur.push_back(next[i]);
		}
	}
	if ((int)cur.size() < minTrackedPts) return false;

	std::vector<uchar> mask;
	cv::Mat H = cv::findHomography(ref, cur, cv::RANSAC, 3.0, mask);
	if (H.empty()) return false;

	std::vector<cv::Point2f> inRef, inCur;
	for (size_t i = 0; i < mask.size(); i++) {
		if (mask[i]) {
			inRef.push_back(ref[i]);
			inCur.push_back(cur[i]);
		}
	}
	
	int minKeep = std::max(minTrackedPts, t.detectedPointCount / 4);
	if ((int)inRef.size() < minKeep) return false;

	std::vector<cv::Point2f> q;
	cv::perspectiveTransform(t.corners, q, H);
	if (!isValidQuad(q)) return false;

	t.H = H;
	t.refPts = inRef;
	t.curPts = inCur;
	return true;
}


bool ofApp::isValidQuad(const std::vector<cv::Point2f> & q) const {
	if (q.size() != 4) return false;
	if (!cv::isContourConvex(q)) return false;
	double area = cv::contourArea(q);
	return area > 900.0 && area < 4.0 * camW * camH;
}

void ofApp::updatePose(Target & t) {
	std::vector<cv::Point2f> q;
	cv::perspectiveTransform(t.corners, q, t.H);

	if (!t.hasPose) {
		t.quad = q;
		t.hasPose = true;
	} else {
		for (int i = 0; i < 4; i++)
			t.quad[i] = t.quad[i] * smoothing + q[i] * (1.0f - smoothing);
	}
	t.Hs = cv::getPerspectiveTransform(t.corners, t.quad);
	updateMesh(t);
}

void ofApp::buildMesh(Target & t) {
	auto & tex = t.video.getTexture();
	if (!tex.isAllocated() || t.corners.empty()) return;

	float tw = t.corners[2].x, th = t.corners[2].y;
	float vw = t.video.getWidth(), vh = t.video.getHeight();

	t.mesh.clear();
	t.mesh.setMode(OF_PRIMITIVE_TRIANGLES);
	t.gridPts.clear();
	for (int j = 0; j <= gridN; j++) {
		for (int i = 0; i <= gridN; i++) {
			float u = (float)i / gridN, v = (float)j / gridN;
			t.gridPts.emplace_back(u * tw, v * th);
			t.mesh.addVertex(glm::vec3(u * tw, v * th, 0));
			t.mesh.addTexCoord(tex.getCoordFromPoint(u * vw, v * vh));
		}
	}
	for (int j = 0; j < gridN; j++) {
		for (int i = 0; i < gridN; i++) {
			int a = j * (gridN + 1) + i, b = a + 1;
			int c = a + (gridN + 1), d = c + 1;
			t.mesh.addTriangle(a, b, c);
			t.mesh.addTriangle(b, d, c);
		}
	}
	t.meshReady = true;
	if (t.hasPose) updateMesh(t);
}

void ofApp::updateMesh(Target & t) {
	if (!t.meshReady || t.Hs.empty()) return;
	std::vector<cv::Point2f> out;
	cv::perspectiveTransform(t.gridPts, out, t.Hs);
	for (size_t i = 0; i < out.size(); i++)
		t.mesh.setVertex(i, glm::vec3(out[i].x, out[i].y, 0));
}

void ofApp::draw() {
	ofSetColor(255);
	cam.draw(0, 0);


	for (auto & t : targets) {
		if (!t.visible || !t.meshReady) continue;
		ofSetColor(255);
		t.video.getTexture().bind();
		t.mesh.draw();
		t.video.getTexture().unbind();
	}

	if (!debug) return;


	const ofColor cols[2] = { ofColor(0, 255, 255), ofColor(255, 200, 0) };
	for (int k = 0; k < 2; k++) {
		auto & t = targets[k];
		if (!t.visible || t.quad.size() != 4) continue;
		ofSetColor(cols[k]);
		ofNoFill();
		ofSetLineWidth(3);
		ofBeginShape();
		for (auto & p : t.quad)
			ofVertex(p.x, p.y);
		ofEndShape(true);
		ofFill();
		for (auto & p : t.curPts)
			ofDrawCircle(p.x, p.y, 2);
		ofDrawBitmapStringHighlight(t.name, t.quad[0].x, t.quad[0].y - 6,
			ofColor(0, 180), cols[k]);
	}
	ofSetLineWidth(1);

	std::string s = "FPS: " + ofToString(ofGetFrameRate(), 1) + "\n";
	for (auto & t : targets) {
		std::string state = t.tracking ? "TRACKING (" + ofToString(t.curPts.size()) + " pts)"
			: (t.visible ? "holding" : "searching");
		s += t.name + ": " + state + "\n";
	}
	s += "[d] debug  [m] mute  [r] reset";
	ofDrawBitmapStringHighlight(s, 10, 20);

	
	float tw = 120;
	for (int k = 0; k < 2; k++) {
		auto & img = targets[k].image;
		if (!img.isAllocated()) continue;
		float th = tw * img.getHeight() / img.getWidth();
		float x = camW - tw - 10, y = 10 + k * (th + 10);
		ofSetColor(255);
		img.draw(x, y, tw, th);
		ofNoFill();
		ofSetColor(cols[k]);
		ofDrawRectangle(x, y, tw, th);
		ofFill();
	}
	ofSetColor(255);
}

void ofApp::keyPressed(int key) {
	if (key == 'd' || key == 'D') debug = !debug;
	if (key == 'm' || key == 'M') {
		muted = !muted;
		for (auto & t : targets)
			t.video.setVolume(muted ? 0.0f : 1.0f);
	}
	if (key == 'r' || key == 'R') {
		for (auto & t : targets) {
			t.tracking = false;
			t.visible = false;
			t.hasPose = false;
		}
	}
}
