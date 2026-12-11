# Copyright 2020 The TensorStore Authors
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
        name = "org_blosc_cblosc",
        strip_prefix = "c-blosc-1381ed04cb8fd1f7ebf45709728853ed1352da31",
        urls = mirror_url("https://github.com/Blosc/c-blosc/archive/1381ed04cb8fd1f7ebf45709728853ed1352da31.tar.gz"),  # main(2026-12-09)
        sha256 = "6a55f24b6cfa7097bdb0760f9689e4d7c4f102f8ace13cfb8321f7cd4563e5e0",
        build_file = Label("//third_party:org_blosc_cblosc/cblosc.BUILD.bazel"),
        system_build_file = Label("//third_party:org_blosc_cblosc/system.BUILD.bazel"),
        cmake_name = "Blosc",
        bazel_to_cmake = {},
        cmake_target_mapping = {
            "//:blosc": "Blosc::blosc",
        },
    )
