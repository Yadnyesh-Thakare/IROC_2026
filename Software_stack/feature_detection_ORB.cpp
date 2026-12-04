/**
 * Mars Explorer - Dynamic Multi-Seed ORB Feature Detection
 * =========================================================
 * Strategy:
 *  1. Load N seed images captured pre-mission.
 *  2. Detect ORB keypoints on all seeds.
 *  3. Cross-match descriptors across ALL seed pairs to find
 *     "common background" features (Mars soil texture that appears
 *     in almost every seed).
 *  4. Build a background descriptor mask – features that appear
 *     in >= BACKGROUND_CONSENSUS_RATIO of seeds are tagged as
 *     "background" and suppressed during live matching.
 *  5. Each seed has a dynamic match threshold proportional to its
 *     unique (non-background) keypoint count – rich seeds get a
 *     higher threshold, sparse seeds a lower one.
 *  6. A snapshot is taken only when the live frame matches a seed
 *     above its individual adaptive threshold.
 *
 * Build:
 *   g++ -O2 -std=c++17 -o feature_detection feature_detection_ORB.cpp \
 *       $(pkg-config --cflags --libs opencv4)
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <filesystem>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// ─── Tuneable constants ────────────────────────────────────────────────────
// Ratio of seeds a feature must appear in to be labelled "background"
static constexpr float BACKGROUND_CONSENSUS_RATIO = 0.5f;
// Lowe's ratio test threshold
static constexpr float LOWE_RATIO = 0.75f;
// RANSAC reprojection threshold for homography
static constexpr float RANSAC_THRESH = 4.0f;
// Geometric inlier distance (pixels)
static constexpr float GEOM_INLIER_DIST = 10.0f;
// Base match count that represents 100 unique keypoints
static constexpr int   BASE_MATCH_THRESHOLD = 8;  // tuned for ORB (was 15 for AKAZE)
// Minimum snapshot interval (ms) to avoid burst saving
static constexpr int   SNAPSHOT_INTERVAL_MS = 1500;
// ──────────────────────────────────────────────────────────────────────────


// ─── Per-seed data ────────────────────────────────────────────────────────
struct SeedData {
    string              name;
    Mat                 image;          // original colour (for display)
    Mat                 processed;      // equalized grayscale
    vector<KeyPoint>    keypoints;      // all keypoints
    Mat                 descriptors;    // all descriptors
    vector<bool>        isBackground;   // true  → common soil feature
    vector<KeyPoint>    uniqueKPs;      // non-background keypoints
    Mat                 uniqueDesc;     // non-background descriptors
    int                 adaptiveThresh; // snapshot trigger count
};
// ──────────────────────────────────────────────────────────────────────────


// ─── Helpers ──────────────────────────────────────────────────────────────

/// Load & pre-process one image from disk
bool loadAndProcess(const string& path, SeedData& sd)
{
    sd.name  = fs::path(path).filename().string();
    sd.image = imread(path);
    if (sd.image.empty()) {
        cerr << "[WARN] Cannot load: " << path << "\n";
        return false;
    }
    if (sd.image.cols > 640 || sd.image.rows > 480)
        resize(sd.image, sd.image, Size(640, 480));

    Mat gray;
    cvtColor(sd.image, gray, COLOR_BGR2GRAY);
    equalizeHist(gray, sd.processed);
    return true;
}

/// Compute adaptive threshold for a seed from its unique-feature count
int computeAdaptiveThreshold(int uniqueKPCount)
{
    // Scale: 100 unique features → BASE_MATCH_THRESHOLD
    // More unique → harder to match (higher bar)
    // Fewer unique → easier trigger (lower bar)
    int thresh = max(5, static_cast<int>(
        BASE_MATCH_THRESHOLD * (uniqueKPCount / 100.0f)));
    return thresh;
}

/// Count how many good (ratio-tested + geom-verified) matches exist
/// between a live frame and one seed's UNIQUE descriptors.
int countGoodMatches(const Mat&             frameDesc,
                     const vector<KeyPoint>& frameKPs,
                     const SeedData&         seed,
                     BFMatcher&              matcher)
{
    if (seed.uniqueDesc.empty() || frameDesc.empty()) return 0;

    vector<vector<DMatch>> knn;
    matcher.knnMatch(seed.uniqueDesc, frameDesc, knn, 2);

    // Ratio test
    vector<DMatch> ratioOK;
    for (const auto& m : knn) {
        if (m.size() > 1 && m[0].distance / m[1].distance < LOWE_RATIO)
            ratioOK.push_back(m[0]);
    }
    if (ratioOK.size() < 4) return static_cast<int>(ratioOK.size());

    // Homography – geometric verification
    vector<Point2f> srcPts, dstPts;
    for (const auto& m : ratioOK) {
        srcPts.push_back(seed.uniqueKPs[m.queryIdx].pt);
        dstPts.push_back(frameKPs[m.trainIdx].pt);
    }
    Mat H = findHomography(srcPts, dstPts, RANSAC, RANSAC_THRESH);
    if (H.empty()) return static_cast<int>(ratioOK.size());

    int inliers = 0;
    for (size_t i = 0; i < ratioOK.size(); ++i) {
        vector<Point2f> p = {srcPts[i]}, tp;
        perspectiveTransform(p, tp, H);
        if (norm(tp[0] - dstPts[i]) < GEOM_INLIER_DIST) ++inliers;
    }
    return inliers;
}
// ──────────────────────────────────────────────────────────────────────────


int main(int argc, char** argv)
{
    // ── Step 1: Collect seed image paths ──────────────────────────────────
    vector<string> seedPaths;

    if (argc > 1) {
        // Paths provided as command-line args
        for (int i = 1; i < argc; ++i)
            seedPaths.push_back(argv[i]);
    } else {
        // Auto-discover *.jpg / *.jpeg / *.png in current directory
        // that start with "seed_"
        for (const auto& entry : fs::directory_iterator(".")) {
            string fn = entry.path().filename().string();
            string ext = entry.path().extension().string();
            // lowercase ext check
            transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if ((ext == ".jpg" || ext == ".jpeg" || ext == ".png") &&
                fn.rfind("seed_", 0) == 0) {
                seedPaths.push_back(entry.path().string());
            }
        }
        sort(seedPaths.begin(), seedPaths.end());

        if (seedPaths.empty()) {
            // Fallback: single legacy seed
            seedPaths.push_back("test17.jpeg");
            cout << "[INFO] No seed_ images found – using test17.jpeg as fallback\n";
        }
    }

    cout << "═══════════════════════════════════════════════════════\n";
    cout << "  Mars Explorer – Dynamic Multi-Seed Feature Detection \n";
    cout << "═══════════════════════════════════════════════════════\n";
    cout << "[INFO] Seed images found: " << seedPaths.size() << "\n";


    // ── Step 2: Load all seeds & detect features ───────────────────────────
    // ORB: fast binary descriptor, NORM_HAMMING compatible – no matcher change needed
    auto detector = ORB::create(1000); // 1000 features per image
    vector<SeedData> seeds;
    seeds.reserve(seedPaths.size());

    for (const auto& path : seedPaths) {
        SeedData sd;
        if (!loadAndProcess(path, sd)) continue;

        detector->detectAndCompute(sd.processed, noArray(),
                                   sd.keypoints, sd.descriptors);
        if (sd.keypoints.empty()) {
            cerr << "[WARN] No keypoints in " << sd.name << " – skipping\n";
            continue;
        }
        sd.isBackground.assign(sd.keypoints.size(), false);
        cout << "  [Seed] " << sd.name
             << "  keypoints: " << sd.keypoints.size() << "\n";
        seeds.push_back(move(sd));
    }

    if (seeds.empty()) {
        cerr << "[ERROR] No usable seed images – aborting.\n";
        return 1;
    }

    // ── Step 3: Cross-match to identify background features ───────────────
    //
    // For every seed A, count how many of its keypoints consistently match
    // keypoints in OTHER seeds (after ratio test).  A keypoint matched in
    // >= BACKGROUND_CONSENSUS_RATIO of the remaining seeds is "background".
    //
    cout << "\n[INFO] Analysing background (common soil texture)...\n";

    BFMatcher bgMatcher(NORM_HAMMING, false);
    const int N = static_cast<int>(seeds.size());

    if (N > 1) {
        // vote[seedIdx][kpIdx] = number of other seeds it matched
        vector<vector<int>> votes(N);
        for (int a = 0; a < N; ++a)
            votes[a].assign(seeds[a].keypoints.size(), 0);

        for (int a = 0; a < N; ++a) {
            for (int b = 0; b < N; ++b) {
                if (a == b) continue;

                vector<vector<DMatch>> knn;
                bgMatcher.knnMatch(seeds[a].descriptors,
                                   seeds[b].descriptors, knn, 2);

                for (const auto& m : knn) {
                    if (m.size() > 1 &&
                        m[0].distance / m[1].distance < LOWE_RATIO) {
                        votes[a][m[0].queryIdx]++;
                    }
                }
            }
        }

        // Tag as background if matched in ≥ threshold fraction of other seeds
        int bgThreshold = max(1, static_cast<int>(
            (N - 1) * BACKGROUND_CONSENSUS_RATIO));

        int totalBg = 0;
        for (int a = 0; a < N; ++a) {
            for (size_t k = 0; k < seeds[a].keypoints.size(); ++k) {
                if (votes[a][k] >= bgThreshold) {
                    seeds[a].isBackground[k] = true;
                    ++totalBg;
                }
            }
            cout << "  [Seed] " << seeds[a].name
                 << "  background features suppressed: "
                 << count(seeds[a].isBackground.begin(),
                          seeds[a].isBackground.end(), true)
                 << " / " << seeds[a].keypoints.size() << "\n";
        }
        cout << "[INFO] Total background descriptors suppressed: "
             << totalBg << "\n";
    } else {
        cout << "[INFO] Only one seed – background suppression skipped.\n";
    }


    // ── Step 4: Build unique (non-background) descriptor sets ─────────────
    for (auto& sd : seeds) {
        for (size_t k = 0; k < sd.keypoints.size(); ++k) {
            if (!sd.isBackground[k]) {
                sd.uniqueKPs.push_back(sd.keypoints[k]);
                sd.uniqueDesc.push_back(sd.descriptors.row(static_cast<int>(k)));
            }
        }
        sd.adaptiveThresh = computeAdaptiveThreshold(
            static_cast<int>(sd.uniqueKPs.size()));

        cout << "  [Seed] " << sd.name
             << "  unique keypoints: " << sd.uniqueKPs.size()
             << "  → adaptive threshold: " << sd.adaptiveThresh << "\n";
    }

    cout << "\n[INFO] Starting live camera feed. Press 'q' or ESC to exit.\n\n";


    // ── Step 5: Open camera ────────────────────────────────────────────────
    VideoCapture cap(0, CAP_V4L2);  // bypass GStreamer → no position warning
    if (!cap.isOpened()) {
        cerr << "[ERROR] Could not open webcam.\n";
        return 1;
    }

    BFMatcher liveMatcher(NORM_HAMMING, false);
    int snapshotCount = 0;
    auto lastSnapshotTime = chrono::steady_clock::now();

    Mat frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) { cerr << "[WARN] Empty frame\n"; break; }

        // Pre-process live frame
        Mat frameGray, frameProc;
        cvtColor(frame, frameGray, COLOR_BGR2GRAY);
        equalizeHist(frameGray, frameProc);

        vector<KeyPoint> frameKPs;
        Mat frameDesc;
        detector->detectAndCompute(frameProc, noArray(), frameKPs, frameDesc);

        // ── Step 6: Match against each seed – compute ONCE, cache results ──
        vector<int> seedMatchCounts(N, 0);
        int bestMatches = 0;
        int bestSeedIdx = -1;

        for (int s = 0; s < N; ++s) {
            seedMatchCounts[s] = countGoodMatches(frameDesc, frameKPs,
                                                  seeds[s], liveMatcher);
            if (seedMatchCounts[s] > bestMatches) {
                bestMatches = seedMatchCounts[s];
                bestSeedIdx = s;
            }
        }

        // ── Step 7: Display ───────────────────────────────────────────────
        Mat camDisplay = frame.clone();

        // Draw frame keypoints
        drawKeypoints(camDisplay, frameKPs, camDisplay,
                      Scalar(255, 100, 0),
                      DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

        string matchText = "No seed matched";
        Scalar textColor = Scalar(0, 165, 255);

        if (bestSeedIdx >= 0) {
            const auto& best = seeds[bestSeedIdx];
            int thresh = best.adaptiveThresh;
            matchText  = "Seed: " + best.name
                       + "  Matches: " + to_string(bestMatches)
                       + "/" + to_string(thresh);
            textColor  = (bestMatches >= thresh)
                       ? Scalar(0, 255, 0) : Scalar(0, 165, 255);
        }

        putText(camDisplay, matchText,
                Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.65, textColor, 2);
        putText(camDisplay, "Frame KPs: " + to_string(frameKPs.size()),
                Point(10, 60), FONT_HERSHEY_SIMPLEX, 0.65,
                Scalar(255, 255, 255), 2);

        // Show per-seed match bars – reuse cached counts
        for (int s = 0; s < N; ++s) {
            int matches = seedMatchCounts[s];   // already computed above
            int thresh  = seeds[s].adaptiveThresh;
            int yPos    = 100 + s * 28;
            float ratio = (thresh > 0)
                        ? min(1.0f, matches / static_cast<float>(thresh))
                        : 0.0f;
            int barLen  = static_cast<int>(ratio * 150);
            Scalar barColor = (matches >= thresh)
                            ? Scalar(0, 255, 0) : Scalar(0, 165, 255);

            rectangle(camDisplay,
                      Point(10, yPos - 12), Point(10 + barLen, yPos + 4),
                      barColor, FILLED);
            string label = seeds[s].name + " " +
                           to_string(matches) + "/" + to_string(thresh);
            putText(camDisplay, label,
                    Point(170, yPos), FONT_HERSHEY_SIMPLEX, 0.5,
                    Scalar(220, 220, 220), 1);
        }

        imshow("Mars Explorer – Live Feed", camDisplay);

        // ── Step 8: Take snapshot if best seed threshold exceeded ──────────
        if (bestSeedIdx >= 0 &&
            bestMatches >= seeds[bestSeedIdx].adaptiveThresh)
        {
            auto now = chrono::steady_clock::now();
            auto elapsed = chrono::duration_cast<chrono::milliseconds>(
                now - lastSnapshotTime).count();

            if (elapsed >= SNAPSHOT_INTERVAL_MS) {
                auto t  = time(nullptr);
                auto tm = *localtime(&t);
                ostringstream oss;
                oss << "snapshot_" << put_time(&tm, "%Y%m%d_%H%M%S")
                    << "_seed" << bestSeedIdx
                    << "_m" << bestMatches << ".jpg";
                string filename = oss.str();

                if (imwrite(filename, frame)) {
                    cout << "✓ Snapshot: " << filename
                         << "  (seed: " << seeds[bestSeedIdx].name
                         << ", matches: " << bestMatches
                         << "/" << seeds[bestSeedIdx].adaptiveThresh << ")\n";
                    ++snapshotCount;
                    lastSnapshotTime = now;
                }
            }
        }

        int key = waitKey(1);
        if (key == 27 || key == 'q') break;
    }

    cap.release();
    destroyAllWindows();
    cout << "\nTotal snapshots saved: " << snapshotCount << "\n";
    return 0;
}
