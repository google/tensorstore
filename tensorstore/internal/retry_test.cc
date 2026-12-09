// Copyright 2020 The TensorStore Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tensorstore/internal/retry.h"

#include <algorithm>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/time/time.h"

namespace {

using ::tensorstore::internal::BackoffForAttempt;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::Ge;
using ::testing::Gt;
using ::testing::Le;

template <typename Fn>
std::vector<absl::Duration> SampleDurations(int count, Fn fn) {
  std::vector<absl::Duration> samples;
  samples.reserve(count);
  for (int i = 0; i < count; ++i) {
    samples.push_back(fn());
  }
  return samples;
}

TEST(RetryTest, BackoffForAttempt) {
  auto attempt0 = SampleDurations(64, [] {
    return BackoffForAttempt(0, absl::Microseconds(100),
                             absl::Microseconds(1000));
  });
  EXPECT_THAT(attempt0, Each(AllOf(Ge(absl::Microseconds(50)),
                                   Le(absl::Microseconds(100)))));
  auto [min0, max0] = std::minmax_element(attempt0.begin(), attempt0.end());
  EXPECT_THAT(*max0 - *min0, Gt(absl::ZeroDuration()));

  auto attempt1 = SampleDurations(64, [] {
    return BackoffForAttempt(1, absl::Microseconds(100),
                             absl::Microseconds(1000));
  });
  EXPECT_THAT(attempt1, Each(AllOf(Ge(absl::Microseconds(100)),
                                   Le(absl::Microseconds(200)))));
  auto [min1, max1] = std::minmax_element(attempt1.begin(), attempt1.end());
  EXPECT_THAT(*max1 - *min1, Gt(absl::ZeroDuration()));

  auto attempt2 = SampleDurations(64, [] {
    return BackoffForAttempt(2, absl::Microseconds(100),
                             absl::Microseconds(1000));
  });
  EXPECT_THAT(attempt2, Each(AllOf(Ge(absl::Microseconds(200)),
                                   Le(absl::Microseconds(400)))));
  auto [min2, max2] = std::minmax_element(attempt2.begin(), attempt2.end());
  EXPECT_THAT(*max2 - *min2, Gt(absl::ZeroDuration()));
}

TEST(RetryTest, BackoffForAttemptPreservesJitterAtMaxDelay) {
  auto capped = SampleDurations(64, [] {
    return BackoffForAttempt(66, absl::Microseconds(100),
                             absl::Microseconds(1000));
  });
  EXPECT_THAT(capped, Each(AllOf(Ge(absl::Microseconds(500)),
                                 Le(absl::Microseconds(1000)))));
  auto [min_cap, max_cap] = std::minmax_element(capped.begin(), capped.end());
  EXPECT_THAT(*max_cap - *min_cap, Gt(absl::ZeroDuration()));

  // Large initial_delay with large attempt does not overflow.
  auto large = SampleDurations(64, [] {
    return BackoffForAttempt(62, absl::Seconds(1), absl::Seconds(32));
  });
  EXPECT_THAT(large, Each(AllOf(Ge(absl::Seconds(16)), Le(absl::Seconds(32)))));
  auto [min_large, max_large] = std::minmax_element(large.begin(), large.end());
  EXPECT_THAT(*max_large - *min_large, Gt(absl::ZeroDuration()));
}

TEST(RetryTest, BackoffForAttemptSubMicrosecond) {
  EXPECT_EQ(absl::Nanoseconds(500),
            BackoffForAttempt(0, absl::Nanoseconds(500), absl::Seconds(1)));
}

}  // namespace
