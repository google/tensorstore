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
        name = "aws_c_auth",
        sha256 = "faa8ac8aff348d5e69e4598a0e9a48efe049cd4410cec2a5988dcf68f6a14fd2",
        doc_version = "1.1.0",
        strip_prefix = "aws-c-auth-1.1.0",
        urls = mirror_url("https://github.com/awslabs/aws-c-auth/archive/v1.1.0.tar.gz"),
        remove_paths = ["VERSION"],
        build_file = Label("//third_party:aws_c_auth/aws_c_auth.BUILD.bazel"),
        cmake_name = "aws_c_auth",
        cmake_target_mapping = {
            "@aws_c_auth//:aws_c_auth": "aws_c_auth::aws_c_auth",
        },
        bazel_to_cmake = {},
    )
