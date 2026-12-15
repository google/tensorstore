// Copyright 2022 The TensorStore Authors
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

#include <stdint.h>

#include <string>
#include <string_view>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/strings/cord.h"
#include "riegeli/bytes/cord_reader.h"
#include "riegeli/bytes/cord_writer.h"
#include "riegeli/bytes/string_reader.h"
#include "tensorstore/internal/image/image_info.h"
#include "tensorstore/internal/image/webp_reader.h"
#include "tensorstore/internal/image/webp_writer.h"
#include "tensorstore/util/endian.h"
#include "tensorstore/util/span.h"
#include "tensorstore/util/status_testutil.h"

namespace {

using ::tensorstore::IsOk;
using ::tensorstore::StatusIs;
using ::tensorstore::internal_image::ImageInfo;
using ::tensorstore::internal_image::WebPReader;
using ::tensorstore::internal_image::WebPReaderOptions;
using ::tensorstore::internal_image::WebPWriter;
using ::tensorstore::internal_image::WebPWriterOptions;
using ::testing::ElementsAreArray;

// https://developers.google.com/speed/webp/docs/riff_container
MATCHER(HasValidWebPRiffHeader, negation
                                    ? "does not have a valid WebP RIFF header"
                                    : "has a valid WebP RIFF header") {
  if (arg.size() < 12) {
    *result_listener << "size is " << arg.size() << " (< 12)";
    return false;
  }
  const std::string header(arg.Subcord(0, 12));
  const std::string_view view(header);
  if (view.substr(0, 4) != "RIFF" || view.substr(8, 4) != "WEBP") {
    *result_listener << "does not have a RIFF....WEBP header";
    return false;
  }
  const uint32_t riff_size =
      tensorstore::little_endian::Load32(view.data() + 4);
  if (riff_size != arg.size() - 8) {
    *result_listener << "RIFF size " << riff_size << " != cord size - 8 ("
                     << (arg.size() - 8) << ")";
    return false;
  }
  return true;
}

TEST(WebPTest, Decode) {
  // https://shoonia.github.io/1x1/#405060ff
  static constexpr unsigned char data[] = {
      0x52, 0x49, 0x46, 0x46, 0x1e, 0x00, 0x00, 0x00, 0x57, 0x45,
      0x42, 0x50, 0x56, 0x50, 0x38, 0x4c, 0x11, 0x00, 0x00, 0x00,
      0x2f, 0x00, 0x00, 0x00, 0x00, 0x07, 0x50, 0xa8, 0x02, 0x15,
      0xac, 0xff, 0x81, 0x88, 0xe8, 0x7f, 0x00, 0x00,
  };

  WebPReader decoder;
  riegeli::StringReader string_reader(reinterpret_cast<const char*>(data),
                                      sizeof(data));
  ASSERT_THAT(decoder.Initialize(&string_reader), IsOk());

  const auto info = decoder.GetImageInfo();
  EXPECT_EQ((ImageInfo{1, 1, 3}), info);

  uint8_t pixel[3] = {};
  ASSERT_THAT(decoder.Decode(pixel), IsOk());

  EXPECT_EQ(0x40, pixel[0]);
  EXPECT_EQ(0x50, pixel[1]);
  EXPECT_EQ(0x60, pixel[2]);
}

TEST(WebPTest, EncodeDecode) {
  uint8_t pixels[3] = {1, 2, 3};

  absl::Cord encoded;
  {
    WebPWriter encoder;
    riegeli::CordWriter cord_writer(&encoded);
    ASSERT_THAT(encoder.Initialize(&cord_writer), IsOk());

    ASSERT_THAT(encoder.Encode(ImageInfo{1, 1, 3}, pixels), IsOk());
    ASSERT_THAT(encoder.Done(), IsOk());
  }

  EXPECT_THAT(encoded, HasValidWebPRiffHeader());

  {
    WebPReader decoder;
    riegeli::CordReader cord_reader(&encoded);
    ASSERT_THAT(decoder.Initialize(&cord_reader), IsOk());

    const auto& info = decoder.GetImageInfo();
    EXPECT_EQ((ImageInfo{1, 1, 3}), info);

    uint8_t new_pixels[3] = {};
    ASSERT_THAT(decoder.Decode(new_pixels), IsOk());
    EXPECT_THAT(new_pixels, ElementsAreArray(pixels));
  }
}

TEST(WebPTest, CorruptData) {
  static constexpr unsigned char data[] = {
      0x52, 0x49, 0x46, 0x46, 0x20, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50,
      0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  };

  riegeli::StringReader string_reader(reinterpret_cast<const char*>(data),
                                      sizeof(data));

  WebPReader decoder;
  EXPECT_THAT(decoder.Initialize(&string_reader),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
