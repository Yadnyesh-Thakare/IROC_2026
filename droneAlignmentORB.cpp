#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <vector>
#include <cmath>
#include <iostream>
#include <algorithm>

// ─── Helper: draw a rotated, scaled, offset rectangle ─────────────────
static void drawOrientedRect(cv::Mat& img,
                             cv::Point2f center,
                             cv::Size2f size,
                             float angleDeg,
                             const cv::Scalar& color,
                             int thickness = 2)
{
    cv::RotatedRect rr(center, size, angleDeg);
    cv::Point2f verts[4];
    rr.points(verts);
    for (int i = 0; i < 4; ++i)
        cv::line(img, verts[i], verts[(i + 1) % 4], color, thickness, cv::LINE_AA);
}

// ─── DroneAlignmentORB class ──────────────────────────────────────────
class DroneAlignmentORB {
private:
    cv::Ptr<cv::ORB> orb;
    cv::Mat referenceImage;
    std::vector<cv::KeyPoint> referenceKeypoints;
    cv::Mat referenceDescriptors;

public:
    DroneAlignmentORB(int maxFeatures = 1000) {
        orb = cv::ORB::create(maxFeatures);
    }

    void setReferenceSnapshot(const cv::Mat& image) {
        referenceImage = image.clone();
        cv::Mat gray;
        if (referenceImage.channels() == 3)
            cv::cvtColor(referenceImage, gray, cv::COLOR_BGR2GRAY);
        else
            gray = referenceImage;
        orb->detectAndCompute(gray, cv::noArray(), referenceKeypoints, referenceDescriptors);
    }

    const cv::Mat& getRefImage() const { return referenceImage; }

    // ── Alignment result ──────────────────────────────────────────────
    struct AlignmentData {
        float offsetX    = 0.f;   // px shift in X (positive = object is right of center)
        float offsetY    = 0.f;   // px shift in Y (positive = object is below center)
        float scaleZ     = 1.f;   // area ratio  (>1 = closer, <1 = farther)
        float yawAngle   = 0.f;   // degrees      (positive = CW rotation)
        float confidence = 0.f;
        int   matchedFeatures = 0;
        cv::Mat homography;
        std::vector<cv::Point2f> projectedCorners;
    };

    // ── Analyze one camera frame ──────────────────────────────────────
    AlignmentData analyzeFrame(const cv::Mat& currentFrame) {
        AlignmentData result;

        cv::Mat gray;
        if (currentFrame.channels() == 3)
            cv::cvtColor(currentFrame, gray, cv::COLOR_BGR2GRAY);
        else
            gray = currentFrame;

        std::vector<cv::KeyPoint> curKP;
        cv::Mat curDesc;
        orb->detectAndCompute(gray, cv::noArray(), curKP, curDesc);

        if (referenceDescriptors.empty() || curDesc.empty())
            return result;

        // KNN match + Lowe's ratio test
        cv::BFMatcher matcher(cv::NORM_HAMMING);
        std::vector<std::vector<cv::DMatch>> knn;
        matcher.knnMatch(referenceDescriptors, curDesc, knn, 2);

        const float RATIO = 0.75f;
        std::vector<cv::DMatch> good;
        std::vector<cv::Point2f> ptsRef, ptsCur;

        for (auto& m : knn) {
            if (m.size() < 2) continue;
            if (m[0].distance < RATIO * m[1].distance) {
                good.push_back(m[0]);
                ptsRef.push_back(referenceKeypoints[m[0].queryIdx].pt);
                ptsCur.push_back(curKP[m[0].trainIdx].pt);
            }
        }

        result.matchedFeatures = (int)good.size();
        if (result.matchedFeatures < 8) return result;   // need enough for a reliable H

        // Homography via RANSAC
        std::vector<unsigned char> mask;
        cv::Mat H = cv::findHomography(ptsRef, ptsCur, cv::RANSAC, 3.0, mask);
        if (H.empty()) return result;

        result.homography = H;

        // Inlier count + confidence
        int inliers = 0;
        for (auto v : mask) inliers += (v != 0);
        result.confidence = (float)inliers / (float)result.matchedFeatures;

        // ── Project reference corners into frame ──────────────────────
        float rw = (float)referenceImage.cols;
        float rh = (float)referenceImage.rows;
        std::vector<cv::Point2f> refCorners = {
            {0, 0}, {rw, 0}, {rw, rh}, {0, rh}
        };
        cv::perspectiveTransform(refCorners, result.projectedCorners, H);

        // ── Centroid offset (X, Y) ────────────────────────────────────
        cv::Point2f centroid(0, 0);
        for (auto& p : result.projectedCorners) centroid += p;
        centroid *= 0.25f;

        cv::Point2f frameCenter((float)currentFrame.cols / 2.f,
                                (float)currentFrame.rows / 2.f);
        result.offsetX = centroid.x - frameCenter.x;
        result.offsetY = centroid.y - frameCenter.y;

        // ── Scale / Z ─────────────────────────────────────────────────
        double projArea = cv::contourArea(result.projectedCorners);
        double refArea  = (double)rw * (double)rh;
        result.scaleZ   = (refArea > 0) ? (float)(projArea / refArea) : 1.f;

        // ── Yaw angle from homography ─────────────────────────────────
        // For a planar homography the top-left 2x2 block encodes rotation+scale.
        // Yaw ≈ atan2(h10, h00) gives the in-plane rotation component.
        double h00 = H.at<double>(0, 0);
        double h10 = H.at<double>(1, 0);
        result.yawAngle = (float)(std::atan2(h10, h00) * 180.0 / CV_PI);

        return result;
    }

    // ── Movement suggestion (4 DOF) ──────────────────────────────────
    struct Movement {
        float moveX = 0.f;   // negative = go left
        float moveY = 0.f;   // negative = go up
        float moveZ = 0.f;   // negative = go farther away
        float rotYaw = 0.f;  // negative = rotate CCW
    };

    Movement getCameraMovement(const AlignmentData& d) {
        Movement mv;
        if (d.confidence < 0.25f) return mv;

        mv.moveX  = -d.offsetX * 0.5f;
        mv.moveY  = -d.offsetY * 0.5f;
        mv.moveZ  = -(d.scaleZ - 1.0f) * 50.f;   // proportional correction
        mv.rotYaw = -d.yawAngle * 0.5f;
        return mv;
    }
};

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// main
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
int main(int argc, char** argv) {

    // ── Parse arguments ───────────────────────────────────────────────
    std::string refPath = (argc > 1) ? argv[1] : "test22.jpeg";
    std::string camArg  = (argc > 2) ? argv[2] : "0";

    std::cout << "Reference image : " << refPath << "\n";
    std::cout << "Camera argument : " << camArg  << "\n";

    cv::Mat refImg = cv::imread(refPath);
    if (refImg.empty()) {
        std::cerr << "Cannot load reference image '" << refPath << "'\n";
        return -1;
    }

    DroneAlignmentORB aligner(1000);
    aligner.setReferenceSnapshot(refImg);

    // ── Open camera ───────────────────────────────────────────────────
    cv::VideoCapture cam;
    int camIdx = -1;
    if (camArg.rfind("/dev/video", 0) == 0)
        camIdx = std::stoi(camArg.substr(10));
    else
        camIdx = std::stoi(camArg);

    cam.open(camIdx, cv::CAP_V4L2);
    if (!cam.isOpened()) {
        std::cerr << "Cannot open camera " << camArg << "\n";
        return -1;
    }

    const std::string WIN = "Drone Alignment – 4 DOF";
    cv::namedWindow(WIN, cv::WINDOW_AUTOSIZE);

    std::cout << "Press ESC to exit.\n";

    // ── Precompute reference thumbnail for overlay ────────────────────
    const int THUMB_H = 120;
    cv::Mat refThumb;
    {
        float aspect = (float)refImg.cols / (float)refImg.rows;
        int thumbW = (int)(THUMB_H * aspect);
        cv::resize(refImg, refThumb, cv::Size(thumbW, THUMB_H));
    }

    // ── Aspect ratio of reference (used for green target rect) ────────
    float refAspect = (float)refImg.cols / (float)refImg.rows;

    // ── Main loop ─────────────────────────────────────────────────────
    while (true) {
        cv::Mat frame;
        cam >> frame;
        if (frame.empty()) break;

        auto data = aligner.analyzeFrame(frame);
        auto mv   = aligner.getCameraMovement(data);

        int fw = frame.cols;
        int fh = frame.rows;
        cv::Point2f center(fw / 2.f, fh / 2.f);

        // ── Green target rectangle (fixed, centered, ~40% of frame) ──
        float greenH = fh * 0.40f;
        float greenW = greenH * refAspect;
        drawOrientedRect(frame, center, cv::Size2f(greenW, greenH), 0.f,
                         cv::Scalar(0, 255, 0), 3);

        // Label
        cv::putText(frame, "TARGET",
                    cv::Point((int)(center.x - greenW / 2), (int)(center.y - greenH / 2) - 8),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);

        // ── Red current-POV rectangle ─────────────────────────────────
        if (data.confidence >= 0.25f && !data.projectedCorners.empty()) {
            // Red rect: same base size as green, but shifted, scaled, rotated
            float redW = greenW * data.scaleZ;
            float redH = greenH * data.scaleZ;
            cv::Point2f redCenter(center.x + data.offsetX,
                                  center.y + data.offsetY);

            drawOrientedRect(frame, redCenter, cv::Size2f(redW, redH),
                             data.yawAngle, cv::Scalar(0, 0, 255), 3);

            // Label
            cv::putText(frame, "CURRENT",
                        cv::Point((int)(redCenter.x - redW / 2),
                                  (int)(redCenter.y - redH / 2) - 8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 2);

            // ── Draw arrow from red centroid → green centroid ─────────
            cv::arrowedLine(frame,
                            cv::Point((int)redCenter.x, (int)redCenter.y),
                            cv::Point((int)center.x,    (int)center.y),
                            cv::Scalar(255, 255, 0), 2, cv::LINE_AA, 0, 0.3);
        }

        // ── Directional guidance text ─────────────────────────────────
        int textY = fh - 140;
        const auto white  = cv::Scalar(255, 255, 255);
        const auto yellow = cv::Scalar(0, 255, 255);
        const auto green  = cv::Scalar(0, 255, 0);

        auto putLabel = [&](const std::string& label, const std::string& val,
                            const cv::Scalar& col, int y) {
            cv::putText(frame, label + val,
                        cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX,
                        0.55, col, 2);
        };

        if (data.confidence >= 0.25f) {
            // X guidance
            std::string xDir = (data.offsetX > 20) ? "Move LEFT  <<<"
                             : (data.offsetX < -20) ? "Move RIGHT >>>"
                             : "X Aligned";
            putLabel("X: ", xDir, (std::abs(data.offsetX) < 20 ? green : yellow), textY);

            // Y guidance
            std::string yDir = (data.offsetY > 20) ? "Move UP    ^^^"
                             : (data.offsetY < -20) ? "Move DOWN  vvv"
                             : "Y Aligned";
            putLabel("Y: ", yDir, (std::abs(data.offsetY) < 20 ? green : yellow), textY + 25);

            // Z guidance
            std::string zDir = (data.scaleZ > 1.15f) ? "Move BACK  (farther)"
                             : (data.scaleZ < 0.85f) ? "Move FORWARD (closer)"
                             : "Z Aligned";
            putLabel("Z: ", zDir,
                     (data.scaleZ > 0.85f && data.scaleZ < 1.15f ? green : yellow),
                     textY + 50);

            // Yaw guidance
            std::string yawDir = (data.yawAngle > 5.f)  ? "Rotate CCW  <~"
                               : (data.yawAngle < -5.f) ? "Rotate CW   ~>"
                               : "Yaw Aligned";
            putLabel("Yaw: ", yawDir,
                     (std::abs(data.yawAngle) < 5.f ? green : yellow),
                     textY + 75);
        } else {
            putLabel("", "Low confidence – move reference into view",
                     cv::Scalar(0, 0, 255), textY);
        }

        // ── Numeric HUD (top-right) ──────────────────────────────────
        {
            char buf[128];
            int tx = fw - 310;
            int ty = 25;
            const auto hudCol = cv::Scalar(220, 220, 220);

            std::snprintf(buf, sizeof(buf), "OffsetX : %+.1f px", data.offsetX);
            cv::putText(frame, buf, cv::Point(tx, ty),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, hudCol, 1);

            std::snprintf(buf, sizeof(buf), "OffsetY : %+.1f px", data.offsetY);
            cv::putText(frame, buf, cv::Point(tx, ty + 22),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, hudCol, 1);

            std::snprintf(buf, sizeof(buf), "ScaleZ  : %.2f",    data.scaleZ);
            cv::putText(frame, buf, cv::Point(tx, ty + 44),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, hudCol, 1);

            std::snprintf(buf, sizeof(buf), "Yaw     : %+.1f deg", data.yawAngle);
            cv::putText(frame, buf, cv::Point(tx, ty + 66),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, hudCol, 1);

            std::snprintf(buf, sizeof(buf), "Conf    : %.0f%%  Matches: %d",
                          data.confidence * 100.f, data.matchedFeatures);
            cv::putText(frame, buf, cv::Point(tx, ty + 88),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, hudCol, 1);
        }

        // ── Reference thumbnail overlay (top-left) ───────────────────
        {
            int border = 2;
            cv::Rect roi(5, 5, refThumb.cols, refThumb.rows);
            if (roi.x + roi.width <= fw && roi.y + roi.height <= fh) {
                // Semi-transparent background
                cv::Mat overlay = frame(roi).clone();
                cv::addWeighted(overlay, 0.3, refThumb, 0.7, 0, frame(roi));
                cv::rectangle(frame, roi, cv::Scalar(0, 255, 0), border);
                cv::putText(frame, "REF",
                            cv::Point(roi.x + 4, roi.y + roi.height - 6),
                            cv::FONT_HERSHEY_SIMPLEX, 0.4,
                            cv::Scalar(0, 255, 0), 1);
            }
        }

        // ── Console output ────────────────────────────────────────────
        if (data.confidence > 0.25f) {
            std::cout << "\rX=" << std::showpos << data.offsetX
                      << "  Y=" << data.offsetY
                      << "  Z=" << std::noshowpos << data.scaleZ
                      << "  Yaw=" << std::showpos << data.yawAngle
                      << "  conf=" << std::noshowpos << (int)(data.confidence * 100) << "%"
                      << "  matches=" << data.matchedFeatures
                      << "        " << std::flush;
        }

        cv::imshow(WIN, frame);
        if (cv::waitKey(30) == 27) break;
    }

    cam.release();
    cv::destroyAllWindows();
    return 0;
}