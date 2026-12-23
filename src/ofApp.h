#pragma once

#include "ofMain.h"
#include "ofxCv.h"


struct Target {
	std::string name;

	ofImage image;
	cv::Mat gray;
	std::vector<cv::KeyPoint> keypoints;
	cv::Mat descriptors;
	std::vector<cv::Point2f> corners; 


	ofVideoPlayer video;
	ofMesh mesh; 
	std::vector<cv::Point2f> gridPts;
	bool meshReady = false;

	bool tracking = false;
	bool visible = false;
	bool hasPose = false;
	int lostFrames = 0;
	int detectedPointCount = 0;
	cv::Mat H;
	cv::Mat Hs;
	std::vector<cv::Point2f> refPts;
	std::vector<cv::Point2f> curPts;
	std::vector<cv::Point2f> quad;
};

class ofApp : public ofBaseApp {
public:
	void setup() override;
	void update() override;
	void draw() override;
	void keyPressed(int key) override;

private:
	void setupTarget(Target & t, const std::string & imageFile, const std::string & videoFile);
	void processTarget(Target & t);
	bool detectTarget(Target & t);
	bool trackTarget(Target & t);
	void updatePose(Target & t);
	void buildMesh(Target & t);
	void updateMesh(Target & t);
	void computeFrameFeatures();
	bool isValidQuad(const std::vector<cv::Point2f> & q) const;
	static cv::Mat toGray(const cv::Mat & src);

	ofVideoGrabber cam;
	int camW = 640, camH = 480;

	cv::Ptr<cv::ORB> orbTarget, orbFrame;
	cv::BFMatcher matcher { cv::NORM_HAMMING };

	cv::Mat gray, prevGray;
	std::vector<cv::KeyPoint> frameKeypoints;
	cv::Mat frameDescriptors;
	bool frameFeaturesReady = false;

	Target targets[2];

	bool debug = true;
	bool muted = true;

	// tuning
	const float ratioThresh = 0.75f;
	const int minGoodMatches = 15;
	const int minInliers = 12;
	const int minTrackedPts = 10;
	const int holdFrames = 6;
	const float smoothing = 0.5f; 
	const int gridN = 10; 
};
