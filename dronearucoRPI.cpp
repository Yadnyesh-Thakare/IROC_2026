/*
 * droneAlignmentAruco.cpp
 * ──────────────────────────────────────────────────────────────────────
 * ArUco-marker-based drone alignment for RPi 4 + Pixhawk.
 *
 * Algorithm:
 *   1. Detect ArUco markers each frame  (~5-8 ms on RPi4)
 *   2. Compute marker center from 4 corners
 *   3. On SPACE / height-interval trigger → store reference center
 *   4. Each subsequent frame: error = current_center − reference_center
 *   5. PID controller → velocity commands (vx, vy, vz, vyaw)
 *   6. Write velocity struct to POSIX shared memory
 *      (a separate MAVLink process reads it and sends to Pixhawk)
 *
 * Build:
 *   cmake . && make aruco_align
 * Run:
 *   ./aruco_align --camera 0 --marker-id 0 --marker-size 0.15
 * ──────────────────────────────────────────────────────────────────────
 */

#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include <iostream>
#include <cmath>
#include <cstring>
#include <string>
#include <chrono>

// POSIX shared memory
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Shared memory velocity command structure
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
struct VelocityCmd {
    float vx;       // m/s  body-frame forward/back
    float vy;       // m/s  body-frame left/right
    float vz;       // m/s  up/down
    float vyaw;     // rad/s  yaw rate
    uint8_t valid;  // 1 = data is fresh, 0 = stale
};

static const char* SHM_NAME = "/drone_velocity_shm";

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  PID Controller – lightweight, RPi-friendly, with anti-windup
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class PIDController {
public:
    float Kp, Ki, Kd;          // gains
    float deadZone;            // error below this → output 0
    float outMin, outMax;      // output saturation
    float integralMax;         // anti-windup clamp on integral term

    // Readable terms for HUD / telemetry
    float lastP = 0.f, lastI = 0.f, lastD = 0.f;

    PIDController(float kp = 0.f, float ki = 0.f, float kd = 0.f,
                  float dead = 0.f, float oMin = -1.f, float oMax = 1.f,
                  float iMax = 5.f)
        : Kp(kp), Ki(ki), Kd(kd), deadZone(dead),
          outMin(oMin), outMax(oMax), integralMax(iMax) {}

    // Call once per frame with current error and dt (seconds)
    float compute(float error, float dt) {
        // Dead zone: if error is small enough, reset and output 0
        if (std::fabs(error) < deadZone) {
            integral_ = 0.f;  // prevent integral creep in dead zone
            prevError_ = error;
            lastP = lastI = lastD = 0.f;
            return 0.f;
        }

        // ── P term ────────────────────────────────────────────────────
        lastP = Kp * error;

        // ── I term (trapezoidal integration + anti-windup clamp) ──────
        if (dt > 0.f) {
            integral_ += 0.5f * (error + prevError_) * dt;
            // Anti-windup: clamp integral accumulator
            integral_ = std::max(-integralMax, std::min(integralMax, integral_));
        }
        lastI = Ki * integral_;

        // ── D term (derivative on error, filtered) ────────────────────
        lastD = 0.f;
        if (dt > 0.f && initialized_) {
            float rawD = (error - prevError_) / dt;
            // Simple low-pass filter (α = 0.3) to reduce noise
            filteredD_ = 0.3f * rawD + 0.7f * filteredD_;
            lastD = Kd * filteredD_;
        }

        prevError_ = error;
        initialized_ = true;

        // ── Sum + saturate ────────────────────────────────────────────
        float output = lastP + lastI + lastD;
        return std::max(outMin, std::min(outMax, output));
    }

    void reset() {
        integral_    = 0.f;
        prevError_   = 0.f;
        filteredD_   = 0.f;
        initialized_ = false;
        lastP = lastI = lastD = 0.f;
    }

private:
    float integral_    = 0.f;
    float prevError_   = 0.f;
    float filteredD_   = 0.f;
    bool  initialized_ = false;
};

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  ArucoAligner – lightweight ArUco-based alignment engine
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class ArucoAligner {
public:
    // ── Alignment result ──────────────────────────────────────────────
    struct AlignmentResult {
        float errorX    = 0.f;   // px  (positive = marker is RIGHT of ref)
        float errorY    = 0.f;   // px  (positive = marker is BELOW ref)
        float errorZ    = 0.f;   // ratio (>1 = closer than ref, <1 = farther)
        float errorYaw  = 0.f;   // degrees (positive = CW rotation)
        float confidence = 0.f;  // 0..1
        bool  detected  = false;
        cv::Point2f markerCenter;
        float markerArea = 0.f;
    };

    // ── Constructor ───────────────────────────────────────────────────
    ArucoAligner(int targetMarkerId = 0, float markerSizeM = 0.15f)
        : targetId_(targetMarkerId), markerSize_(markerSizeM)
    {
        // DICT_6X6_250: standard 6x6 dictionary
        // OpenCV 4.7+: getPredefinedDictionary returns by value, not cv::Ptr
        dictionary_ = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_250);

        // OpenCV 4.7+: DetectorParameters::create() removed; use direct construction
        // ── Tuned for RPi performance ─────────────────────────────────
        detectorParams_.adaptiveThreshWinSizeMin  = 5;
        detectorParams_.adaptiveThreshWinSizeMax  = 23;
        detectorParams_.adaptiveThreshWinSizeStep = 5;
        detectorParams_.minMarkerPerimeterRate     = 0.03;
        detectorParams_.maxMarkerPerimeterRate     = 4.0;
        detectorParams_.polygonalApproxAccuracyRate = 0.05;
        detectorParams_.cornerRefinementMethod =
            cv::aruco::CORNER_REFINE_NONE;  // fastest
    }

    // ── Take reference snapshot ───────────────────────────────────────
    bool takeSnapshot(const cv::Mat& frame) {
        AlignmentResult res = detect(frame);
        if (!res.detected) return false;

        refCenter_ = res.markerCenter;
        refArea_   = res.markerArea;
        refYaw_    = computeYaw(lastCorners_);
        hasRef_    = true;

        // Reset all PID controllers on new reference
        pidX_.reset();
        pidY_.reset();
        pidZ_.reset();
        pidYaw_.reset();

        // Store thumbnail for HUD overlay
        cv::resize(frame, refThumb_, cv::Size(160, 120));
        return true;
    }

    bool hasReference() const { return hasRef_; }
    const cv::Mat& getRefThumb() const { return refThumb_; }

    // ── Detect + compute alignment error ──────────────────────────────
    AlignmentResult detectAndAlign(const cv::Mat& frame) {
        AlignmentResult res = detect(frame);
        if (!res.detected || !hasRef_) return res;

        // X/Y error in pixels (current − reference)
        res.errorX = res.markerCenter.x - refCenter_.x;
        res.errorY = res.markerCenter.y - refCenter_.y;

        // Z error: area ratio (current / reference)
        res.errorZ = (refArea_ > 0.f) ? (res.markerArea / refArea_) : 1.f;

        // Yaw error
        float curYaw = computeYaw(lastCorners_);
        res.errorYaw = curYaw - refYaw_;
        // Normalize to [-180, 180]
        while (res.errorYaw >  180.f) res.errorYaw -= 360.f;
        while (res.errorYaw < -180.f) res.errorYaw += 360.f;

        res.confidence = 1.0f;  // ArUco detection is binary: found or not
        return res;
    }

    // ── Convert error to velocity command (PID controller) ─────────────
    VelocityCmd getVelocityCommand(const AlignmentResult& res,
                                    int frameW, int frameH,
                                    float dt) {
        VelocityCmd cmd = {0.f, 0.f, 0.f, 0.f, 0};

        if (!res.detected || !hasRef_) return cmd;

        // Normalize pixel error to [-1, 1] range
        float normX = res.errorX / (float)(frameW / 2);
        float normY = res.errorY / (float)(frameH / 2);
        float zErr  = res.errorZ - 1.0f;   // 0 = matched scale

        // PID compute for each axis
        // X: marker right of ref → drone moves right (positive vy)
        cmd.vy   = pidX_.compute(normX, dt);

        // Y: marker below ref → drone moves forward (positive vx)
        // (camera faces down: image Y → body X)
        cmd.vx   = pidY_.compute(normY, dt);

        // Z: area ratio error
        cmd.vz   = pidZ_.compute(zErr, dt);

        // Yaw: degree error
        cmd.vyaw = pidYaw_.compute(res.errorYaw, dt);

        cmd.valid = 1;
        return cmd;
    }

    // ── Access PID state for HUD / telemetry ──────────────────────────
    const PIDController& getPidX()   const { return pidX_; }
    const PIDController& getPidY()   const { return pidY_; }
    const PIDController& getPidZ()   const { return pidZ_; }
    const PIDController& getPidYaw() const { return pidYaw_; }

private:
    int        targetId_;
    float      markerSize_;
    // OpenCV 4.7+: these are value types, not cv::Ptr
    cv::aruco::Dictionary        dictionary_;
    cv::aruco::DetectorParameters detectorParams_;

    // Reference state
    bool         hasRef_    = false;
    cv::Point2f  refCenter_ = {0.f, 0.f};
    float        refArea_   = 0.f;
    float        refYaw_    = 0.f;
    cv::Mat      refThumb_;

    // Cached corners from last detection (for yaw)
    std::vector<cv::Point2f> lastCorners_;

    // ── PID controllers (4-axis) ──────────────────────────────────────
    //  Tuning guide:  Kp = aggressive response
    //                 Ki = eliminate steady-state error (keep small!)
    //                 Kd = dampen oscillation
    //              deadZone   outMin  outMax  iMax
    PIDController pidX_   {0.30f, 0.05f, 0.08f, 0.05f, -0.5f,  0.5f, 2.0f};
    PIDController pidY_   {0.30f, 0.05f, 0.08f, 0.05f, -0.5f,  0.5f, 2.0f};
    PIDController pidZ_   {0.50f, 0.03f, 0.10f, 0.10f, -0.3f,  0.3f, 1.0f};
    PIDController pidYaw_ {0.01f, 0.002f,0.005f,3.00f, -0.5f,  0.5f, 50.f};

    // ── Core detection (no homography, no descriptors) ────────────────
    AlignmentResult detect(const cv::Mat& frame) {
        AlignmentResult res;

        cv::Mat gray;
        if (frame.channels() == 3)
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        else
            gray = frame;

        std::vector<std::vector<cv::Point2f>> corners;
        std::vector<int> ids;
        cv::aruco::detectMarkers(gray, dictionary_, corners, ids,
                                 detectorParams_);  // pass by value is fine

        // Find our target marker
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == targetId_) {
                res.detected = true;
                lastCorners_ = corners[i];

                // Center = average of 4 corners
                res.markerCenter = {0.f, 0.f};
                for (auto& c : corners[i]) {
                    res.markerCenter.x += c.x;
                    res.markerCenter.y += c.y;
                }
                res.markerCenter *= 0.25f;

                // Area = |contourArea| of 4 corners
                res.markerArea = (float)std::fabs(
                    cv::contourArea(corners[i]));

                break;
            }
        }
        return res;
    }

    // ── Yaw from top edge of marker ───────────────────────────────────
    //  ArUco corners are ordered: TL, TR, BR, BL
    //  Top edge vector = TR - TL → atan2 gives orientation
    float computeYaw(const std::vector<cv::Point2f>& corners) {
        if (corners.size() < 4) return 0.f;
        float dx = corners[1].x - corners[0].x;
        float dy = corners[1].y - corners[0].y;
        return (float)(std::atan2(dy, dx) * 180.0 / CV_PI);
    }
};

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Helper: draw a rotated rectangle (for HUD)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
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
        cv::line(img, verts[i], verts[(i + 1) % 4], color, thickness,
                 cv::LINE_AA);
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Parse CLI arguments
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
struct Config {
    int    cameraIdx      = 0;
    int    markerId       = 23;
    float  markerSize     = 0.15f;   // meters
    float  heightInterval = 2.0f;    // meters (for auto-snapshot)
    int    frameW         = 640;
    int    frameH         = 480;
};

static Config parseArgs(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--camera"     && i + 1 < argc) cfg.cameraIdx      = std::stoi(argv[++i]);
        if (a == "--marker-id"  && i + 1 < argc) cfg.markerId       = std::stoi(argv[++i]);
        if (a == "--marker-size"&& i + 1 < argc) cfg.markerSize     = std::stof(argv[++i]);
        if (a == "--height-interval" && i+1<argc) cfg.heightInterval = std::stof(argv[++i]);
        if (a == "--width"      && i + 1 < argc) cfg.frameW         = std::stoi(argv[++i]);
        if (a == "--height"     && i + 1 < argc) cfg.frameH         = std::stoi(argv[++i]);
    }
    return cfg;
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  main
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
int main(int argc, char** argv) {
    Config cfg = parseArgs(argc, argv);

    std::cout << "═══════════════════════════════════════════════\n";
    std::cout << "  ArUco Drone Alignment System\n";
    std::cout << "  Camera     : " << cfg.cameraIdx << "\n";
    std::cout << "  Marker ID  : " << cfg.markerId << "\n";
    std::cout << "  Marker Size: " << cfg.markerSize << " m\n";
    std::cout << "  Resolution : " << cfg.frameW << "x" << cfg.frameH << "\n";
    std::cout << "═══════════════════════════════════════════════\n";
    std::cout << "  SPACE = take reference snapshot\n";
    std::cout << "  ESC   = exit\n";
    std::cout << "═══════════════════════════════════════════════\n\n";

    // ── Open camera ───────────────────────────────────────────────────
    cv::VideoCapture cam;
    cam.open(cfg.cameraIdx, cv::CAP_V4L2);
    if (!cam.isOpened()) {
        std::cerr << "Cannot open camera " << cfg.cameraIdx << "\n";
        return -1;
    }
    cam.set(cv::CAP_PROP_FRAME_WIDTH,  cfg.frameW);
    cam.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.frameH);

    // ── Setup shared memory ───────────────────────────────────────────
    int shmFd = shm_open(SHM_NAME, O_CREAT | O_RDWR, 0666);
    if (shmFd < 0) {
        std::cerr << "Failed to create shared memory\n";
        return -1;
    }
    ftruncate(shmFd, sizeof(VelocityCmd));
    VelocityCmd* shmPtr = (VelocityCmd*)mmap(nullptr, sizeof(VelocityCmd),
                                              PROT_READ | PROT_WRITE,
                                              MAP_SHARED, shmFd, 0);
    if (shmPtr == MAP_FAILED) {
        std::cerr << "Failed to mmap shared memory\n";
        return -1;
    }
    std::memset(shmPtr, 0, sizeof(VelocityCmd));

    // ── Create aligner ────────────────────────────────────────────────
    ArucoAligner aligner(cfg.markerId, cfg.markerSize);

    const std::string WIN = "ArUco Drone Alignment";
    cv::namedWindow(WIN, cv::WINDOW_AUTOSIZE);

    int snapshotCount = 0;
    auto lastFpsTime = std::chrono::steady_clock::now();
    auto lastLoopTime = std::chrono::steady_clock::now();
    int frameCount = 0;
    float fps = 0.f;

    // ── Main loop ─────────────────────────────────────────────────────
    while (true) {
        cv::Mat frame;
        cam >> frame;
        if (frame.empty()) break;

        auto t0 = std::chrono::steady_clock::now();

        // ── Compute dt for PID ────────────────────────────────────────
        float dt = std::chrono::duration<float>(t0 - lastLoopTime).count();
        dt = std::max(0.001f, std::min(dt, 0.5f));  // clamp to sane range
        lastLoopTime = t0;

        // ── Detect and align ──────────────────────────────────────────
        auto result = aligner.detectAndAlign(frame);

        auto t1 = std::chrono::steady_clock::now();
        float procMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

        // ── Compute velocity (PID) + write to shared memory ───────────
        VelocityCmd cmd = aligner.getVelocityCommand(result,
                                                      frame.cols, frame.rows,
                                                      dt);
        std::memcpy(shmPtr, &cmd, sizeof(VelocityCmd));

        // ── FPS counter ───────────────────────────────────────────────
        frameCount++;
        auto now = std::chrono::steady_clock::now();
        float elapsed = std::chrono::duration<float>(now - lastFpsTime).count();
        if (elapsed >= 1.0f) {
            fps = (float)frameCount / elapsed;
            frameCount = 0;
            lastFpsTime = now;
        }

        // ════════════════════════════════════════════════════════════════
        //  HUD rendering
        // ════════════════════════════════════════════════════════════════
        int fw = frame.cols;
        int fh = frame.rows;
        cv::Point2f center(fw / 2.f, fh / 2.f);

        // ── Crosshair at frame center ─────────────────────────────────
        cv::line(frame, cv::Point(fw/2 - 20, fh/2),
                        cv::Point(fw/2 + 20, fh/2),
                        cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        cv::line(frame, cv::Point(fw/2, fh/2 - 20),
                        cv::Point(fw/2, fh/2 + 20),
                        cv::Scalar(0, 255, 0), 1, cv::LINE_AA);

        // ── Green target zone (40% of frame) ──────────────────────────
        float greenSz = fh * 0.40f;
        drawOrientedRect(frame, center, cv::Size2f(greenSz, greenSz), 0.f,
                         cv::Scalar(0, 255, 0), 2);
        cv::putText(frame, "TARGET",
                    cv::Point((int)(center.x - greenSz/2),
                              (int)(center.y - greenSz/2) - 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45,
                    cv::Scalar(0, 255, 0), 1);

        if (result.detected) {
            // ── Draw detected marker outline ──────────────────────────
            cv::circle(frame,
                       cv::Point((int)result.markerCenter.x,
                                 (int)result.markerCenter.y),
                       6, cv::Scalar(0, 0, 255), -1);

            if (aligner.hasReference()) {
                // ── Red rect showing current marker position ──────────
                float redSz = greenSz * result.errorZ;
                cv::Point2f redCenter(center.x + result.errorX,
                                      center.y + result.errorY);
                drawOrientedRect(frame, redCenter,
                                 cv::Size2f(redSz, redSz),
                                 result.errorYaw,
                                 cv::Scalar(0, 0, 255), 2);
                cv::putText(frame, "CURRENT",
                            cv::Point((int)(redCenter.x - redSz/2),
                                      (int)(redCenter.y - redSz/2) - 6),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45,
                            cv::Scalar(0, 0, 255), 1);

                // ── Arrow: current → target ───────────────────────────
                cv::arrowedLine(frame,
                    cv::Point((int)redCenter.x, (int)redCenter.y),
                    cv::Point((int)center.x,    (int)center.y),
                    cv::Scalar(255, 255, 0), 2, cv::LINE_AA, 0, 0.3);

                // ── Directional guidance text ─────────────────────────
                int ty = fh - 130;
                const auto green  = cv::Scalar(0, 255, 0);
                const auto yellow = cv::Scalar(0, 255, 255);

                auto label = [&](const std::string& txt, const cv::Scalar& col,
                                 int y) {
                    cv::putText(frame, txt, cv::Point(10, y),
                                cv::FONT_HERSHEY_SIMPLEX, 0.50, col, 2);
                };

                // X
                std::string xDir = (result.errorX > 15) ? ">>> Move RIGHT"
                                 : (result.errorX < -15) ? "<<< Move LEFT"
                                 : "= X Aligned";
                label("X: " + xDir,
                      (std::fabs(result.errorX) < 15 ? green : yellow), ty);

                // Y
                std::string yDir = (result.errorY > 15) ? "vvv Move FWD"
                                 : (result.errorY < -15) ? "^^^ Move BACK"
                                 : "= Y Aligned";
                label("Y: " + yDir,
                      (std::fabs(result.errorY) < 15 ? green : yellow), ty+22);

                // Z
                std::string zDir = (result.errorZ > 1.15f) ? "^ Move UP"
                                 : (result.errorZ < 0.85f) ? "v Move DOWN"
                                 : "= Z Aligned";
                label("Z: " + zDir,
                      (std::fabs(result.errorZ - 1.f) < 0.15f ? green : yellow),
                      ty + 44);

                // Yaw
                std::string yawDir = (result.errorYaw > 5.f) ? "~> Rotate CW"
                                   : (result.errorYaw < -5.f) ? "<~ Rotate CCW"
                                   : "= Yaw Aligned";
                label("Yaw: " + yawDir,
                      (std::fabs(result.errorYaw) < 5.f ? green : yellow),
                      ty + 66);

                // ── Velocity command readout ──────────────────────────
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "Vel: vx=%+.2f vy=%+.2f vz=%+.2f vyaw=%+.2f",
                              cmd.vx, cmd.vy, cmd.vz, cmd.vyaw);
                label(buf, cv::Scalar(200, 200, 200), ty + 88);

                // ── PID breakdown (P/I/D terms) ──────────────────────
                auto& px = aligner.getPidX();
                auto& py = aligner.getPidY();
                std::snprintf(buf, sizeof(buf),
                              "PID-X P=%+.3f I=%+.3f D=%+.3f",
                              px.lastP, px.lastI, px.lastD);
                label(buf, cv::Scalar(180, 180, 255), ty + 108);

                std::snprintf(buf, sizeof(buf),
                              "PID-Y P=%+.3f I=%+.3f D=%+.3f",
                              py.lastP, py.lastI, py.lastD);
                label(buf, cv::Scalar(180, 180, 255), ty + 126);
            }
        }

        // ── Status: no reference yet ──────────────────────────────────
        if (!aligner.hasReference()) {
            cv::putText(frame, "Press SPACE to take reference snapshot",
                        cv::Point(10, fh - 20),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        cv::Scalar(0, 200, 255), 2);
        }

        // ── Numeric HUD (top-right) ──────────────────────────────────
        {
            char buf[128];
            int tx = fw - 280;
            int tty = 22;
            const auto hud = cv::Scalar(220, 220, 220);

            std::snprintf(buf, sizeof(buf), "ErrorX : %+.1f px",
                          result.errorX);
            cv::putText(frame, buf, cv::Point(tx, tty),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, hud, 1);

            std::snprintf(buf, sizeof(buf), "ErrorY : %+.1f px",
                          result.errorY);
            cv::putText(frame, buf, cv::Point(tx, tty + 20),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, hud, 1);

            std::snprintf(buf, sizeof(buf), "ScaleZ : %.2f",
                          result.errorZ);
            cv::putText(frame, buf, cv::Point(tx, tty + 40),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, hud, 1);

            std::snprintf(buf, sizeof(buf), "Yaw    : %+.1f deg",
                          result.errorYaw);
            cv::putText(frame, buf, cv::Point(tx, tty + 60),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, hud, 1);

            std::snprintf(buf, sizeof(buf), "FPS: %.0f  Proc: %.1fms",
                          fps, procMs);
            cv::putText(frame, buf, cv::Point(tx, tty + 80),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, hud, 1);

            std::snprintf(buf, sizeof(buf), "Marker: %s  Ref: %s",
                          result.detected ? "YES" : "NO",
                          aligner.hasReference() ? "SET" : "NONE");
            cv::putText(frame, buf, cv::Point(tx, tty + 100),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, hud, 1);

            std::snprintf(buf, sizeof(buf), "Snapshots: %d",
                          snapshotCount);
            cv::putText(frame, buf, cv::Point(tx, tty + 120),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, hud, 1);
        }

        // ── Reference thumbnail overlay (top-left) ───────────────────
        if (aligner.hasReference()) {
            const cv::Mat& thumb = aligner.getRefThumb();
            cv::Rect roi(5, 5, thumb.cols, thumb.rows);
            if (roi.x + roi.width <= fw && roi.y + roi.height <= fh) {
                cv::Mat overlay = frame(roi).clone();
                cv::addWeighted(overlay, 0.3, thumb, 0.7, 0, frame(roi));
                cv::rectangle(frame, roi, cv::Scalar(0, 255, 0), 2);
                cv::putText(frame, "REF SNAP",
                            cv::Point(roi.x + 4, roi.y + roi.height - 6),
                            cv::FONT_HERSHEY_SIMPLEX, 0.35,
                            cv::Scalar(0, 255, 0), 1);
            }
        }

        // ── Console output ────────────────────────────────────────────
        if (result.detected && aligner.hasReference()) {
            std::cout << "\rX=" << std::showpos << result.errorX
                      << " Y=" << result.errorY
                      << " Z=" << std::noshowpos << result.errorZ
                      << " Yaw=" << std::showpos << result.errorYaw
                      << std::noshowpos
                      << " vx=" << cmd.vx << " vy=" << cmd.vy
                      << " vz=" << cmd.vz << " vyaw=" << cmd.vyaw
                      << "     " << std::flush;
        }

        cv::imshow(WIN, frame);

        // ── Key handling ──────────────────────────────────────────────
        int key = cv::waitKey(1) & 0xFF;
        if (key == 27) break;                        // ESC
        if (key == 32) {                             // SPACE
            if (aligner.takeSnapshot(frame)) {
                snapshotCount++;
                std::cout << "\n[SNAPSHOT #" << snapshotCount
                          << "] Reference captured at marker center ("
                          << result.markerCenter.x << ", "
                          << result.markerCenter.y << ")\n";
            } else {
                std::cout << "\n[SNAPSHOT FAILED] No marker detected!\n";
            }
        }
    }

    // ── Cleanup ───────────────────────────────────────────────────────
    std::memset(shmPtr, 0, sizeof(VelocityCmd));
    munmap(shmPtr, sizeof(VelocityCmd));
    close(shmFd);
    shm_unlink(SHM_NAME);

    cam.release();
    cv::destroyAllWindows();
    std::cout << "\nClean shutdown.\n";
    return 0;
}
