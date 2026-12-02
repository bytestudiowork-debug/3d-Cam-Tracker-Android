// SPDX-License-Identifier: BSD-3-Clause
// Matching implementation copied from COLMAP src/colmap/feature/sift.cc:
// FindBestMatchesOneWayBruteForce and FindBestMatchesBruteForce.

#include <jni.h>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using RowMajorMatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
constexpr int kDescriptorLength = 128;
constexpr float kSqDescriptorNorm = 512.0f * 512.0f;

std::size_t FindBestMatchesOneWayBruteForce(
    const RowMajorMatrixXf& dot_products, const float max_ratio,
    const float max_distance, std::vector<int>* matches) {
  constexpr float kInvSqDescriptorNorm = static_cast<float>(1. / kSqDescriptorNorm);
  std::size_t num_matches = 0;
  matches->resize(dot_products.rows(), -1);
  for (Eigen::Index i1 = 0; i1 < dot_products.rows(); ++i1) {
    int best_d2_idx = -1;
    float best_dot_product = 0;
    float second_best_dot_product = 0;
    for (Eigen::Index i2 = 0; i2 < dot_products.cols(); ++i2) {
      const float dot_product = dot_products(i1, i2);
      if (dot_product > best_dot_product) {
        best_d2_idx = static_cast<int>(i2);
        second_best_dot_product = best_dot_product;
        best_dot_product = dot_product;
      } else if (dot_product > second_best_dot_product) {
        second_best_dot_product = dot_product;
      }
    }
    if (best_d2_idx == -1) continue;
    const float best_dist_normed =
        std::acos(std::min(kInvSqDescriptorNorm * best_dot_product, 1.0f));
    if (best_dist_normed > max_distance) continue;
    const float second_best_dist_normed = std::acos(
        std::min(kInvSqDescriptorNorm * second_best_dot_product, 1.0f));
    if (best_dist_normed >= max_ratio * second_best_dist_normed) continue;
    ++num_matches;
    (*matches)[i1] = best_d2_idx;
  }
  return num_matches;
}

void FindBestMatchesBruteForce(const RowMajorMatrixXf& dot_products,
    const float max_ratio, const float max_distance, const bool cross_check,
    std::vector<std::pair<int, int>>* matches) {
  matches->clear();
  std::vector<int> matches_1to2;
  const std::size_t num_matches_1to2 = FindBestMatchesOneWayBruteForce(
      dot_products, max_ratio, max_distance, &matches_1to2);
  if (cross_check) {
    RowMajorMatrixXf transposed = dot_products.transpose();
    std::vector<int> matches_2to1;
    const std::size_t num_matches_2to1 = FindBestMatchesOneWayBruteForce(
        transposed, max_ratio, max_distance, &matches_2to1);
    matches->reserve(std::min(num_matches_1to2, num_matches_2to1));
    for (std::size_t i1 = 0; i1 < matches_1to2.size(); ++i1) {
      if (matches_1to2[i1] != -1 && matches_2to1[matches_1to2[i1]] != -1 &&
          matches_2to1[matches_1to2[i1]] == static_cast<int>(i1)) {
        matches->emplace_back(static_cast<int>(i1), matches_1to2[i1]);
      }
    }
  } else {
    matches->reserve(num_matches_1to2);
    for (std::size_t i1 = 0; i1 < matches_1to2.size(); ++i1) {
      if (matches_1to2[i1] != -1) {
        matches->emplace_back(static_cast<int>(i1), matches_1to2[i1]);
      }
    }
  }
}
}  // namespace

extern "C" JNIEXPORT jintArray JNICALL
Java_com_trackstudio_app_motion_opencv_ColmapSiftMatcher_nativeMatch(
    JNIEnv* env, jobject, jbyteArray first, jbyteArray second, jint second_count) {
  if (first == nullptr || second == nullptr || second_count < 2 ||
      second_count > 4096 ||
      env->GetArrayLength(first) != kDescriptorLength ||
      env->GetArrayLength(second) != second_count * kDescriptorLength) return nullptr;

  std::vector<jbyte> first_bytes(kDescriptorLength);
  std::vector<jbyte> second_bytes(static_cast<std::size_t>(second_count) * kDescriptorLength);
  env->GetByteArrayRegion(first, 0, kDescriptorLength, first_bytes.data());
  env->GetByteArrayRegion(second, 0, static_cast<jsize>(second_bytes.size()), second_bytes.data());
  if (env->ExceptionCheck()) return nullptr;

  RowMajorMatrixXf dot_products(1, second_count);
  for (int candidate = 0; candidate < second_count; ++candidate) {
    float dot = 0.0f;
    for (int d = 0; d < kDescriptorLength; ++d) {
      const int a = static_cast<unsigned char>(first_bytes[d]);
      const int b = static_cast<unsigned char>(
          second_bytes[static_cast<std::size_t>(candidate) * kDescriptorLength + d]);
      dot += static_cast<float>(a * b);
    }
    dot_products(0, candidate) = dot;
  }

  std::vector<std::pair<int, int>> matches;
  FindBestMatchesBruteForce(dot_products, 0.8f, 0.7f, true, &matches);
  if (matches.empty()) return nullptr;
  jintArray output = env->NewIntArray(2);
  if (output == nullptr) return nullptr;
  const jint pair[2] = {matches.front().first, matches.front().second};
  env->SetIntArrayRegion(output, 0, 2, pair);
  return output;
}


// Batch counterpart used by the independent planar tracker. This calls the same
// COLMAP FindBestMatchesBruteForce implementation and preserves its ratio,
// angular-distance, and mutual cross-check policy.
extern "C" JNIEXPORT jintArray JNICALL
Java_com_trackstudio_app_planar_ColmapSiftBatchMatcher_nativeMatchMany(
    JNIEnv* env, jobject, jbyteArray query, jint query_count,
    jbyteArray candidates, jint candidate_count) {
  constexpr jint kMaximumQueries = 512;
  constexpr jint kMaximumCandidates = 2048;
  if (query == nullptr || candidates == nullptr ||
      query_count < 2 || query_count > kMaximumQueries ||
      candidate_count < 2 || candidate_count > kMaximumCandidates ||
      env->GetArrayLength(query) != query_count * kDescriptorLength ||
      env->GetArrayLength(candidates) != candidate_count * kDescriptorLength) {
    return nullptr;
  }

  const std::size_t query_size =
      static_cast<std::size_t>(query_count) * kDescriptorLength;
  const std::size_t candidate_size =
      static_cast<std::size_t>(candidate_count) * kDescriptorLength;
  std::vector<jbyte> query_bytes(query_size);
  std::vector<jbyte> candidate_bytes(candidate_size);
  env->GetByteArrayRegion(query, 0, static_cast<jsize>(query_size), query_bytes.data());
  env->GetByteArrayRegion(candidates, 0, static_cast<jsize>(candidate_size),
                          candidate_bytes.data());
  if (env->ExceptionCheck()) return nullptr;

  RowMajorMatrixXf dot_products(query_count, candidate_count);
  for (int q = 0; q < query_count; ++q) {
    const std::size_t query_offset =
        static_cast<std::size_t>(q) * kDescriptorLength;
    for (int c = 0; c < candidate_count; ++c) {
      const std::size_t candidate_offset =
          static_cast<std::size_t>(c) * kDescriptorLength;
      float dot = 0.0f;
      for (int d = 0; d < kDescriptorLength; ++d) {
        const int a = static_cast<unsigned char>(query_bytes[query_offset + d]);
        const int b = static_cast<unsigned char>(candidate_bytes[candidate_offset + d]);
        dot += static_cast<float>(a * b);
      }
      dot_products(q, c) = dot;
    }
  }

  std::vector<std::pair<int, int>> matches;
  FindBestMatchesBruteForce(dot_products, 0.8f, 0.7f, true, &matches);
  if (matches.empty()) return nullptr;
  std::vector<jint> flattened;
  flattened.reserve(matches.size() * 2);
  for (const auto& match : matches) {
    flattened.push_back(static_cast<jint>(match.first));
    flattened.push_back(static_cast<jint>(match.second));
  }
  jintArray output = env->NewIntArray(static_cast<jsize>(flattened.size()));
  if (output == nullptr) return nullptr;
  env->SetIntArrayRegion(output, 0, static_cast<jsize>(flattened.size()),
                         flattened.data());
  return output;
}
