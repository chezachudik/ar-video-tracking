# AR Video Tracking

Detects and tracks two image targets (`road.png`, `bridge.png`) in the webcam stream and plays a video clip (`road.mp4`, `bridge.mp4`) on top of each target, following its position, rotation, scale and perspective.

Built with openFrameworks 0.12.1 (Visual Studio 2026, Windows) and the `ofxOpenCv` + `ofxCv` addons.

## Method

- **Detection:** ORB features, Hamming kNN matching with Lowe's ratio test (0.75), and a RANSAC homography.
- **Tracking:** Lucas–Kanade optical flow on the inlier points. It falls back to detection when too many points are lost.
- **Rendering:** smoothed corners; the video is drawn on a grid mesh warped by the homography. Each video plays only while its target is visible.

## Run

1. Put this folder in `of_v0.12.1_vs_64_release/apps/myApps/`.
2. Open `ARVideoTracker.sln`, choose **Release / x64**, and press **F5**.
3. Show the targets (printed or on a phone screen) to the webcam.

Media files are in `bin/data/`.

Keys: `d` debug view, `m` mute, `r` reset tracking.

## Demo video

[Add link here]
