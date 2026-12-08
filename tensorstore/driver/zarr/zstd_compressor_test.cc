// Copyright 2023 The TensorStore Authors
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

#include <stddef.h>
#include <stdint.h>

#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/strings/cord.h"
#include <nlohmann/json_fwd.hpp>
#include "riegeli/bytes/cord_reader.h"
#include "riegeli/bytes/cord_writer.h"
#include "riegeli/bytes/writer.h"
#include "riegeli/zstd/zstd_reader.h"
#include "tensorstore/driver/zarr/compressor.h"
#include "tensorstore/util/status_testutil.h"

namespace {

using ::tensorstore::StatusIs;
using ::tensorstore::internal_zarr::Compressor;
using ::testing::HasSubstr;

// Tests that a small input round trips.
TEST(ZstdCompressorTest, SmallRoundtrip) {
  auto compressor =
      Compressor::FromJson({{"id", "zstd"}, {"level", 6}}).value();
  const absl::Cord input("The quick brown fox jumped over the lazy dog.");
  absl::Cord encode_result, decode_result;
  TENSORSTORE_ASSERT_OK(compressor->Encode(input, &encode_result, 1));
  TENSORSTORE_ASSERT_OK(compressor->Decode(encode_result, &decode_result, 1));
  EXPECT_EQ(input, decode_result);
}

// Tests that specifying a level of 1 gives the same result as not specifying a
// level.
TEST(ZstdCompressorTest, DefaultLevel) {
  auto compressor1 = Compressor::FromJson({{"id", "zstd"}}).value();
  auto compressor2 =
      Compressor::FromJson({{"id", "zstd"}, {"level", 1}}).value();
  const absl::Cord input("The quick brown fox jumped over the lazy dog.");
  absl::Cord encode_result1, encode_result2;
  TENSORSTORE_ASSERT_OK(compressor1->Encode(input, &encode_result1, 1));
  TENSORSTORE_ASSERT_OK(compressor2->Encode(input, &encode_result2, 1));
  EXPECT_EQ(encode_result1, encode_result2);
}

// Tests that specifying a level of 9 works.
TEST(ZstdCompressorTest, NonDefaultLevel) {
  auto compressor =
      Compressor::FromJson({{"id", "zstd"}, {"level", 9}}).value();
  const absl::Cord input("The quick brown fox jumped over the lazy dog.");
  absl::Cord encode_result;
  TENSORSTORE_ASSERT_OK(compressor->Encode(input, &encode_result, 1));
  absl::Cord decode_result;
  TENSORSTORE_ASSERT_OK(compressor->Decode(encode_result, &decode_result, 1));
  EXPECT_EQ(input, decode_result);
}

// Tests that an invalid parameter gives an error.
TEST(ZstdCompressorTest, InvalidParameter) {
  EXPECT_THAT(Compressor::FromJson({{"id", "zstd"}, {"level", "6"}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Error parsing object member \"level\": ")));
  EXPECT_THAT(Compressor::FromJson({{"id", "zstd"}, {"level", -131073}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Error parsing object member \"level\": ")));
  EXPECT_THAT(Compressor::FromJson({{"id", "zstd"}, {"level", 23}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Error parsing object member \"level\": ")));
  EXPECT_THAT(Compressor::FromJson({{"id", "zstd"}, {"foo", 10}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Object includes extra members: \"foo\"")));
}

TEST(ZstdCompressorTest, ToJson) {
  auto compressor =
      Compressor::FromJson({{"id", "zstd"}, {"level", 5}}).value();
  EXPECT_EQ(nlohmann::json({{"id", "zstd"}, {"level", 5}}),
            compressor.ToJson());
}

TEST(ZstdCompressorTest, PledgedSize) {
  auto compressor =
      Compressor::FromJson({{"id", "zstd"}, {"level", 6}}).value();
  const absl::Cord input("The quick brown fox jumped over the lazy dog.");

  // Test with pledged_size = -1
  {
    absl::Cord encoded;
    riegeli::CordWriter<absl::Cord*> base_writer(&encoded);
    auto writer = compressor->GetWriter(base_writer, 1, -1);
    // Write directly to `writer` and call `Flush()` before `Close()` to emit
    // the Zstd frame header while the final uncompressed size is still unknown.
    ASSERT_TRUE(writer->Write(input) && writer->Flush() && writer->Close())
        << writer->status();
    EXPECT_TRUE(base_writer.Close());

    riegeli::CordReader<> reader(&encoded);
    EXPECT_EQ(riegeli::ZstdUncompressedSize(reader), std::nullopt);

    absl::Cord decoded;
    TENSORSTORE_ASSERT_OK(compressor->Decode(encoded, &decoded, 1));
    EXPECT_EQ(input, decoded);
  }

  // Test with pledged_size = input.size()
  {
    absl::Cord encoded;
    riegeli::CordWriter<absl::Cord*> base_writer(&encoded);
    auto writer = compressor->GetWriter(base_writer, 1,
                                        static_cast<int64_t>(input.size()));
    ASSERT_TRUE(writer->Write(input) && writer->Flush() && writer->Close())
        << writer->status();
    EXPECT_TRUE(base_writer.Close());

    riegeli::CordReader<> reader(&encoded);
    EXPECT_EQ(riegeli::ZstdUncompressedSize(reader), input.size());

    absl::Cord decoded;
    TENSORSTORE_ASSERT_OK(compressor->Decode(encoded, &decoded, 1));
    EXPECT_EQ(input, decoded);
  }
}

}  // namespace
