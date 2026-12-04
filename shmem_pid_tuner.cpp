/*
 * shmem_pid_tuner.cpp
 * ══════════════════════════════════════════════════════════════════════════════
 * PID-aware MAVLink velocity commander for RPi 4 + Pixhawk.
 *
 * Data flow:
 *
 *   ┌──────────────────────────────────────────────────────────────────────┐
 *   │  droneAlignmentAruco.cpp  (vision process)                           │
 *   │   → writes VelocityCmd  to  /drone_velocity_shm                     │
 *   └──────────────────────────────┬───────────────────────────────────────┘
 *                                  │ (POSIX shared memory, zero-copy)
 *   ┌──────────────────────────────▼───────────────────────────────────────┐
 *   │  drone_sensor_reader.py  (Python MAVLink bridge)                     │
 *   │   → writes SensorData   to  /drone_sensor_shm                       │
 *   └──────────────────────────────┬───────────────────────────────────────┘
 *                                  │ (POSIX shared memory, zero-copy)
 *   ┌──────────────────────────────▼───────────────────────────────────────┐
 *   │  THIS PROCESS  (shmem_pid_tuner)                                     │
 *   │   • Reads VelocityCmd  (ArUco alignment commands)                    │
 *   │   • Reads SensorData   (optical flow + IMU from Python)              │
 *   │   • Fuses both → adaptive PID gain tuning                            │
 *   │   • Blends vision-velocity with sensor-velocity                      │
 *   │   • Sends SET_POSITION_TARGET_LOCAL_NED to Pixhawk via MAVLink       │
 *   └──────────────────────────────────────────────────────────────────────┘
 *
 * Build:
 *   g++ -O2 -std=c++17 shmem_pid_tuner.cpp -o shmem_pid_tuner -lrt -lpthread
 *
 *   (No OpenCV needed here – pure MAVLink + shared memory)
 *
 * MAVLink:
 *   Download mavlink C headers from https://mavlink.io/en/
 *   or install from: sudo apt install libmavlink-dev
 *   Then compile with:  -I/path/to/mavlink/include/mavlink/v2.0
 *
 *   Without MAVLink headers the code compiles with a stub that just prints
 *   the final velocity commands to stdout (useful for testing).
 *
 * Run:
 *   ./shmem_pid_tuner [--port /dev/ttyAMA0] [--baud 57600] [--hz 50]
 *                     [--alpha 0.7] [--dry-run]
 * ══════════════════════════════════════════════════════════════════════════════
 */

#include <iostream>
#include <iomanip>
#include <string>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <thread>
#include <atomic>
#include <csignal>

// POSIX shared memory
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// Serial / UART (for MAVLink)
#include <termios.h>
#include <sys/ioctl.h>

// ──────────────────────────────────────────────────────────────────────────────
//  Try to include MAVLink headers; fall back to stub if unavailable.
// ──────────────────────────────────────────────────────────────────────────────
#if __has_include(<mavlink.h>)
#  include <mavlink.h>
#  define HAVE_MAVLINK 1
#elif __has_include(<ardupilotmega/mavlink.h>)
#  include <ardupilotmega/mavlink.h>
#  define HAVE_MAVLINK 1
#else
#  pragma message("MAVLink headers not found – compiling in DRY-RUN (print-only) mode")
#  define HAVE_MAVLINK 0
#endif

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Shared-memory structure definitions
//  (MUST match the pack format in drone_sensor_reader.py and
//   the struct in droneAlignmentAruco.cpp)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

// Written by droneAlignmentAruco.cpp (vision)
struct VelocityCmd {
    float   vx;       // m/s body-frame forward/back
    float   vy;       // m/s body-frame left/right
    float   vz;       // m/s up/down
    float   vyaw;     // rad/s yaw rate
    uint8_t valid;    // 1 = fresh data
    uint8_t _pad[3];
};
static_assert(sizeof(VelocityCmd) == 20, "VelocityCmd size mismatch");

// Written by drone_sensor_reader.py (Python MAVLink bridge)
// Must match SENSOR_FMT = "=13fB3x"
struct SensorData {
    float   vx_flow;      // raw optical-flow body X (pixel/s or m/s)
    float   vy_flow;      // raw optical-flow body Y
    float   flow_comp_x;  // compensated optical-flow X (m/s)
    float   flow_comp_y;  // compensated optical-flow Y (m/s)
    float   ground_dist;  // rangefinder distance (m)
    float   vx_imu;       // IMU-integrated velocity body X
    float   vy_imu;       // IMU-integrated velocity body Y
    float   vz_imu;       // IMU-integrated velocity body Z
    float   roll;         // rad
    float   pitch;        // rad
    float   yaw;          // rad
    float   alt_rel;      // relative altitude (m)
    float   hdg;          // heading degrees 0-360
    uint8_t valid;
    uint8_t _pad[3];
};
static_assert(sizeof(SensorData) == 56, "SensorData size mismatch");

static const char* SHM_VEL_NAME    = "/drone_velocity_shm";
static const char* SHM_SENSOR_NAME = "/drone_sensor_shm";

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  PID Controller (same tunable class as in droneAlignmentAruco.cpp)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class PIDController {
public:
    float Kp, Ki, Kd;
    float deadZone;
    float outMin, outMax;
    float integralMax;

    float lastP = 0.f, lastI = 0.f, lastD = 0.f;

    PIDController(float kp=0.f, float ki=0.f, float kd=0.f,
                  float dead=0.f, float oMin=-1.f, float oMax=1.f,
                  float iMax=5.f)
        : Kp(kp), Ki(ki), Kd(kd), deadZone(dead),
          outMin(oMin), outMax(oMax), integralMax(iMax) {}

    float compute(float error, float dt) {
        if (std::fabs(error) < deadZone) {
            integral_ = 0.f;
            prevError_ = error;
            lastP = lastI = lastD = 0.f;
            return 0.f;
        }
        lastP = Kp * error;
        if (dt > 0.f) {
            integral_ += 0.5f * (error + prevError_) * dt;
            integral_  = std::max(-integralMax, std::min(integralMax, integral_));
        }
        lastI  = Ki * integral_;
        lastD  = 0.f;
        if (dt > 0.f && initialized_) {
            float rawD = (error - prevError_) / dt;
            filteredD_ = 0.3f * rawD + 0.7f * filteredD_;
            lastD = Kd * filteredD_;
        }
        prevError_   = error;
        initialized_ = true;
        return std::max(outMin, std::min(outMax, lastP + lastI + lastD));
    }

    void reset() {
        integral_ = prevError_ = filteredD_ = 0.f;
        initialized_ = false;
        lastP = lastI = lastD = 0.f;
    }

    // ── Adaptive gain scaling ─────────────────────────────────────────────
    // Scale all gains by a factor (e.g. for altitude-based adaptation)
    void scaleGains(float factor) {
        Kp = std::max(0.001f, Kp * factor);
        Ki = std::max(0.0001f, Ki * factor);
        Kd = std::max(0.0001f, Kd * factor);
    }

private:
    float integral_    = 0.f;
    float prevError_   = 0.f;
    float filteredD_   = 0.f;
    bool  initialized_ = false;
};

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  MAVLink serial helpers (stub if no headers)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#if HAVE_MAVLINK
static int open_serial(const std::string& port, int baud_rate) {
    speed_t baud;
    switch (baud_rate) {
        case 9600:   baud = B9600;   break;
        case 19200:  baud = B19200;  break;
        case 38400:  baud = B38400;  break;
        case 57600:  baud = B57600;  break;
        case 115200: baud = B115200; break;
        default:     baud = B57600;  break;
    }
    int fd = open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) { perror("open serial"); return -1; }

    struct termios tio{};
    tcgetattr(fd, &tio);
    cfmakeraw(&tio);
    cfsetspeed(&tio, baud);
    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cc[VTIME] = 0;
    tio.c_cc[VMIN]  = 0;
    tcsetattr(fd, TCSANOW, &tio);
    return fd;
}

static bool send_mavlink(int fd,
                         uint8_t sysid, uint8_t compid,
                         float vx, float vy, float vz, float vyaw)
{
    mavlink_message_t msg;
    uint8_t buf[MAVLINK_MAX_PACKET_LEN];

    /*
     * SET_POSITION_TARGET_LOCAL_NED — type_mask:
     *   0b0000111111000111 = 0x0FC7 → ignore position & acceleration,
     *   send body-frame velocities + yaw-rate only.
     *   MAV_FRAME_BODY_NED (8) keeps commands in body frame.
     */
    mavlink_msg_set_position_target_local_ned_pack(
        sysid, compid, &msg,
        /*time_boot_ms=*/0,
        /*target_system=*/1,
        /*target_component=*/1,
        /*coordinate_frame=*/MAV_FRAME_BODY_NED,
        /*type_mask=*/0x0FC7,
        0, 0, 0,       // x y z (ignored)
        vx, vy, vz,    // velocities (m/s)
        0, 0, 0,       // accel (ignored)
        0, vyaw        // yaw (ignored), yaw_rate (rad/s)
    );

    int len = (int)mavlink_msg_to_send_buffer(buf, &msg);
    return write(fd, buf, len) == len;
}

static void request_heartbeat(int fd, uint8_t sysid, uint8_t compid) {
    mavlink_message_t msg;
    uint8_t buf[MAVLINK_MAX_PACKET_LEN];
    mavlink_msg_heartbeat_pack(sysid, compid, &msg,
                               MAV_TYPE_GCS,
                               MAV_AUTOPILOT_INVALID,
                               MAV_MODE_FLAG_SAFETY_ARMED,
                               0,
                               MAV_STATE_ACTIVE);
    int len = mavlink_msg_to_send_buffer(buf, &msg);
    write(fd, buf, len);
}
#else
// Stub
static int open_serial(const std::string&, int) { return -1; }
static bool send_mavlink(int, uint8_t, uint8_t,
                         float vx, float vy, float vz, float vyaw)
{
    // In dry-run mode, just print
    std::cout << "[MAVLINK-STUB] SET_POSITION_TARGET "
              << " vx=" << std::fixed << std::setprecision(3) << vx
              << " vy=" << vy << " vz=" << vz << " vyaw=" << vyaw << "\n";
    return true;
}
static void request_heartbeat(int, uint8_t, uint8_t) {}
#endif


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Adaptive PID Tuner
//  Adjusts PID gains dynamically based on sensor feedback.
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class AdaptivePIDTuner {
public:
    // Gains matching droneAlignmentAruco.cpp initial values
    //                    Kp     Ki      Kd    Dead  outMin outMax iMax
    PIDController pidX   {0.30f, 0.05f, 0.08f, 0.05f, -0.5f, 0.5f, 2.0f};
    PIDController pidY   {0.30f, 0.05f, 0.08f, 0.05f, -0.5f, 0.5f, 2.0f};
    PIDController pidZ   {0.50f, 0.03f, 0.10f, 0.10f, -0.3f, 0.3f, 1.0f};
    PIDController pidYaw {0.01f, 0.002f,0.005f,3.00f, -0.5f, 0.5f, 50.f};

    // Base / reference gains (used for scaling reset)
    const float baseKpX  = 0.30f, baseKiX  = 0.05f, baseKdX  = 0.08f;
    const float baseKpY  = 0.30f, baseKiY  = 0.05f, baseKdY  = 0.08f;
    const float baseKpZ  = 0.50f, baseKiZ  = 0.03f, baseKdZ  = 0.10f;
    const float baseKpYaw= 0.01f, baseKiYaw= 0.002f,baseKdYaw= 0.005f;

    // ── Compute fused velocity command ──────────────────────────────────
    // alpha = blend weight for vision command vs sensor-derived correction
    // Returns blended velocity ready to send to Pixhawk
    struct FusedCmd {
        float vx, vy, vz, vyaw;
    };

    FusedCmd update(const VelocityCmd& vis,
                    const SensorData&  sen,
                    float alpha,      // 0=full sensor, 1=full vision
                    float dt)
    {
        /* ── Step 1: Adaptive gain tuning ────────────────────────────────
         *
         * Heuristic rules:
         *  a) High optical-flow velocity  → reduce Kp (already moving fast)
         *  b) High altitude               → reduce all gains (less aggressive)
         *  c) High roll/pitch             → reduce X/Y gains (tilted drone)
         *  d) Near-zero ground distance   → reduce vz gain (close to ground)
         */

        // (a) Flow-speed scale  [0.5 … 1.0]
        float flowSpeed = std::sqrt(sen.flow_comp_x * sen.flow_comp_x +
                                    sen.flow_comp_y * sen.flow_comp_y);
        float flowScale = 1.0f - std::min(0.5f, flowSpeed * 0.25f);

        // (b) Altitude scale  [0.4 … 1.0]  lower at high alt
        float altScale = 1.0f - std::min(0.6f, std::max(0.f, sen.alt_rel - 2.f) * 0.05f);

        // (c) Attitude scale  [0.5 … 1.0]
        float tilt = std::sqrt(sen.roll*sen.roll + sen.pitch*sen.pitch);
        float attScale = 1.0f - std::min(0.5f, tilt * 0.5f);

        // (d) Ground distance damping for Vz
        float gndScale = std::min(1.0f, sen.ground_dist * 2.0f);  // damp below 0.5m

        // Combined scale for X/Y
        float xyScale = flowScale * altScale * attScale;
        xyScale = std::max(0.3f, xyScale);   // never below 30% of base

        // Apply scales to PID gains
        pidX.Kp   = baseKpX   * xyScale;
        pidX.Ki   = baseKiX   * xyScale;
        pidX.Kd   = baseKdX   * xyScale;

        pidY.Kp   = baseKpY   * xyScale;
        pidY.Ki   = baseKiY   * xyScale;
        pidY.Kd   = baseKdY   * xyScale;

        pidZ.Kp   = baseKpZ   * gndScale;
        pidZ.Ki   = baseKiZ   * gndScale;
        pidZ.Kd   = baseKdZ   * gndScale;
        // Yaw mostly fixed (attitude-scale only)
        pidYaw.Kp = baseKpYaw * attScale;
        pidYaw.Ki = baseKiYaw * attScale;
        pidYaw.Kd = baseKdYaw * attScale;

        /* ── Step 2: Sensor-derived residual correction ───────────────────
         *
         * The vision command already corrects marker offset.
         * The optical-flow / IMU gives us actual body velocity.
         * If the drone is already moving in the commanded direction,
         * we reduce the commanded speed to prevent overshoot.
         *
         * residualX = vis.vx  − imu.vx   (how much more we still need)
         * residualY = vis.vy  − imu.vy
         *
         * We PID this residual so converging to zero.
         */
        float resX   = (vis.valid) ? (vis.vx  - sen.vx_imu)  : 0.f;
        float resY   = (vis.valid) ? (vis.vy  - sen.vy_imu)  : 0.f;
        float resZ   = (vis.valid) ? (vis.vz  - sen.vz_imu)  : 0.f;
        float resYaw = (vis.valid) ? vis.vyaw                 : 0.f;

        float corrX   = pidX.compute(resX,   dt);
        float corrY   = pidY.compute(resY,   dt);
        float corrZ   = pidZ.compute(resZ,   dt);
        float corrYaw = pidYaw.compute(resYaw, dt);

        /* ── Step 3: Blend vision command with sensor-corrected command ───
         *
         * If vision is valid: blend.
         * If vision is NOT valid (no marker): use only sensor corrections
         * to hold position (flow-based station-keeping).
         */
        FusedCmd out{};
        if (vis.valid) {
            out.vx   = alpha * vis.vx   + (1.f - alpha) * corrX;
            out.vy   = alpha * vis.vy   + (1.f - alpha) * corrY;
            out.vz   = alpha * vis.vz   + (1.f - alpha) * corrZ;
            out.vyaw = alpha * vis.vyaw + (1.f - alpha) * corrYaw;
        } else {
            // Station-keeping: push back against IMU drift
            out.vx   = -sen.flow_comp_x * 0.4f;
            out.vy   = -sen.flow_comp_y * 0.4f;
            out.vz   = 0.f;
            out.vyaw = 0.f;
        }

        // Final saturation
        auto clamp = [](float v, float lo, float hi) {
            return std::max(lo, std::min(hi, v)); };
        out.vx   = clamp(out.vx,   -0.8f,  0.8f);
        out.vy   = clamp(out.vy,   -0.8f,  0.8f);
        out.vz   = clamp(out.vz,   -0.4f,  0.4f);
        out.vyaw = clamp(out.vyaw, -0.6f,  0.6f);

        // Store for telemetry
        lastXYScale_  = xyScale;
        lastGndScale_ = gndScale;
        lastFlowSpd_  = flowSpeed;

        return out;
    }

    float lastXYScale_  = 1.f;
    float lastGndScale_ = 1.f;
    float lastFlowSpd_  = 0.f;
};


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  CLI args
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
struct Config {
    std::string port  = "/dev/ttyAMA0";
    int   baud        = 57600;
    float hz          = 50.f;          // control loop rate
    float alpha       = 0.7f;          // vision blend weight
    bool  dryRun      = false;         // print commands, do not send
    uint8_t sysid     = 255;           // GCS system ID
    uint8_t compid    = 190;           // GCS component ID
};

static Config parseArgs(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port"  && i+1<argc) cfg.port  = argv[++i];
        if (a == "--baud"  && i+1<argc) cfg.baud  = std::stoi(argv[++i]);
        if (a == "--hz"    && i+1<argc) cfg.hz    = std::stof(argv[++i]);
        if (a == "--alpha" && i+1<argc) cfg.alpha = std::stof(argv[++i]);
        if (a == "--dry-run") cfg.dryRun = true;
    }
    return cfg;
}


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Shared memory open helper
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
static void* open_shm_ro(const char* name, size_t size) {
    int fd = shm_open(name, O_RDONLY, 0444);
    if (fd < 0) return nullptr;
    void* ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    return (ptr == MAP_FAILED) ? nullptr : ptr;
}


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Graceful signal handling
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
static std::atomic<bool> g_running{true};
static void sigHandler(int) { g_running = false; }


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  main
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
int main(int argc, char** argv) {
    Config cfg = parseArgs(argc, argv);

    std::signal(SIGINT,  sigHandler);
    std::signal(SIGTERM, sigHandler);

    std::cout << "═════════════════════════════════════════════════\n"
              << "  Shared Memory PID Tuner / MAVLink Commander\n"
              << "  Port     : " << cfg.port << "\n"
              << "  Baud     : " << cfg.baud << "\n"
              << "  Loop Hz  : " << cfg.hz   << "\n"
              << "  Alpha    : " << cfg.alpha << "  (vision blend)\n"
              << "  Dry-run  : " << (cfg.dryRun ? "YES" : "NO") << "\n"
              << "═════════════════════════════════════════════════\n\n";

    // ── Open UART to Pixhawk ──────────────────────────────────────────────
    int serialFd = -1;
    if (!cfg.dryRun) {
        serialFd = open_serial(cfg.port, cfg.baud);
        if (serialFd < 0) {
            std::cerr << "[ERROR] Cannot open serial port " << cfg.port
                      << " → switching to dry-run mode\n";
            cfg.dryRun = true;
        } else {
            std::cout << "[UART] Opened " << cfg.port << " @ " << cfg.baud << "\n";
        }
    }

    // ── Wait for shared memory to be available ────────────────────────────
    VelocityCmd* velPtr    = nullptr;
    SensorData*  sensorPtr = nullptr;

    std::cout << "[SHM] Waiting for shared memory segments …\n";

    while (g_running && (!velPtr || !sensorPtr)) {
        if (!velPtr)
            velPtr = (VelocityCmd*)open_shm_ro(SHM_VEL_NAME, sizeof(VelocityCmd));
        if (!sensorPtr)
            sensorPtr = (SensorData*)open_shm_ro(SHM_SENSOR_NAME, sizeof(SensorData));

        if (!velPtr || !sensorPtr) {
            std::cout << "[SHM]  vel=" << (velPtr ? "OK" : "wait")
                      << "  sensor=" << (sensorPtr ? "OK" : "wait")
                      << " … retrying in 1 s\r" << std::flush;
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }

    if (!g_running) {
        std::cout << "\n[MAIN] Aborted during SHM wait.\n";
        return 0;
    }

    std::cout << "\n[SHM] Both segments available. Starting control loop.\n\n";

    // ── Setup ─────────────────────────────────────────────────────────────
    AdaptivePIDTuner tuner;
    const float loopDt = 1.f / cfg.hz;
    auto lastLoop  = std::chrono::steady_clock::now();
    auto lastHB    = std::chrono::steady_clock::now();

    uint64_t iter = 0;

    // ── Control loop ──────────────────────────────────────────────────────
    while (g_running) {
        auto t0 = std::chrono::steady_clock::now();

        // dt (clamped to sane range)
        float dt = std::chrono::duration<float>(t0 - lastLoop).count();
        dt = std::max(0.002f, std::min(dt, 0.5f));
        lastLoop = t0;

        // ── Read from shared memory (lock-free snapshot) ──────────────────
        VelocityCmd vis;
        SensorData  sen;
        std::memcpy(&vis, velPtr,    sizeof(VelocityCmd));
        std::memcpy(&sen, sensorPtr, sizeof(SensorData));

        // ── Fuse + adaptive PID tune ──────────────────────────────────────
        auto fused = tuner.update(vis, sen, cfg.alpha, dt);

        // ── Send MAVLink velocity command ─────────────────────────────────
        bool sent = false;
        if (!cfg.dryRun && serialFd >= 0) {
            // Heartbeat every 1 second
            float hbElapsed = std::chrono::duration<float>(t0 - lastHB).count();
            if (hbElapsed >= 1.0f) {
                request_heartbeat(serialFd, cfg.sysid, cfg.compid);
                lastHB = t0;
            }
            sent = send_mavlink(serialFd, cfg.sysid, cfg.compid,
                                fused.vx, fused.vy, fused.vz, fused.vyaw);
        } else {
            sent = send_mavlink(-1, cfg.sysid, cfg.compid,
                                fused.vx, fused.vy, fused.vz, fused.vyaw);
        }

        // ── Console telemetry (every 10 iterations ≈ 5 Hz) ───────────────
        if (iter % 10 == 0) {
            std::cout
                << "\r"
                << "[V=" << (vis.valid ? "Y" : "N") << "]"
                << " vVis("
                    << std::showpos << std::fixed << std::setprecision(2)
                    << vis.vx << "," << vis.vy << "," << vis.vz << ")"
                << " Flow("
                    << std::showpos << std::fixed << std::setprecision(2)
                    << sen.flow_comp_x << "," << sen.flow_comp_y << ")"
                << " IMU("
                    << std::showpos << std::fixed << std::setprecision(2)
                    << sen.vx_imu << "," << sen.vy_imu << "," << sen.vz_imu << ")"
                << std::noshowpos
                << " alt=" << std::setprecision(2) << sen.alt_rel << "m"
                << " → Cmd("
                    << std::showpos << std::setprecision(3)
                    << fused.vx << "," << fused.vy << "," << fused.vz
                    << "," << fused.vyaw << ")"
                << " xyScale=" << std::noshowpos << std::setprecision(2)
                    << tuner.lastXYScale_
                << " gndScale=" << tuner.lastGndScale_
                << (sent ? " ✓" : " ✗")
                << "     "
                << std::flush;
        }

        ++iter;

        // ── Sleep to maintain loop rate ───────────────────────────────────
        float elapsed = std::chrono::duration<float>(
            std::chrono::steady_clock::now() - t0).count();
        float sleepT = loopDt - elapsed;
        if (sleepT > 0.f)
            std::this_thread::sleep_for(
                std::chrono::microseconds((int)(sleepT * 1e6f)));
    }

    // ── Cleanup ───────────────────────────────────────────────────────────
    std::cout << "\n\n[MAIN] Sending zero-velocity stop command …\n";
    if (!cfg.dryRun && serialFd >= 0) {
        send_mavlink(serialFd, cfg.sysid, cfg.compid, 0.f, 0.f, 0.f, 0.f);
        close(serialFd);
    }
    if (velPtr)    munmap(velPtr,    sizeof(VelocityCmd));
    if (sensorPtr) munmap(sensorPtr, sizeof(SensorData));

    std::cout << "[MAIN] Clean shutdown.\n";
    return 0;
}
