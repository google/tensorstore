# Copyright 2024 The TensorStore Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# buildifier: disable=module-docstring

load("@bazel_tools//tools/build_defs/repo:utils.bzl", "maybe")
load(
    "//third_party:repo.bzl",
    "mirror_url",
    "third_party_http_archive",
)

def repo():
    maybe(
        third_party_http_archive,
        name = "aws_c_cal",
        sha256 = "9c6d424d206dd7822aa44fa39ce31575dcbaa83133620abdac8e56e4cea9667c",
        doc_version = "1.0.0",
        strip_prefix = "aws-c-cal-1.0.0",
        urls = mirror_url("https://github.com/awslabs/aws-c-cal/archive/v1.0.0.tar.gz"),
        remove_paths = ["VERSION"],
        build_file = Label("//third_party:aws_c_cal/aws_c_cal.BUILD.bazel"),
        cmake_name = "aws_c_cal",
        cmake_target_mapping = {
            "@aws_c_cal//:aws_c_cal": "aws_c_cal::aws_c_cal",
        },
        bazel_to_cmake = {},
    )
