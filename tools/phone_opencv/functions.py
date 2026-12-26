# What the phone camera page uses of OpenCV. Everything else is left out, so the file loads faster.
core = {'': ['addWeighted', 'copyMakeBorder', 'magnitude', 'meanStdDev', 'minMaxLoc'], 'Algorithm': []}
imgproc = {'': ['approxPolyDP', 'arcLength', 'blur', 'boundingRect', 'Canny', 'circle', 'contourArea', 'convexHull',
                'erode', 'findContours', 'GaussianBlur', 'getRotationMatrix2D', 'getStructuringElement', 'goodFeaturesToTrack',
                'HoughLinesP', 'Laplacian', 'matchTemplate', 'moments', 'morphologyEx', 'rectangle', 'remap', 'resize',
                'Sobel', 'threshold', 'warpAffine', 'warpPerspective']}
video = {'': ['calcOpticalFlowPyrLK']}
features2d = {'Feature2D': ['detectAndCompute'], 'ORB': ['create'], 'DescriptorMatcher': ['knnMatch'], 'BFMatcher': ['create']}
calib3d = {'': ['findHomography', 'solvePnPRansac']}
white_list = makeWhiteList([core, imgproc, video, features2d, calib3d])
