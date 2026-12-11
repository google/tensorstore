# Copyright 2021 The TensorStore Authors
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

# REPO_BRANCH = main

def repo():
    maybe(
        third_party_http_archive,
        name = "re2",
        strip_prefix = "re2-2026-12-08",
        urls = mirror_url("https://github.com/google/re2/archive/2026-12-08.tar.gz"),
        sha256 = "d1f900f69d85bf46f5c3245b447d19f1830cc0d965bc8a5554545489d5244e0e",
        doc_version = "2026-12-08",
        # Cloned from the repo in place of patching the bundled BUILD.bazel
        build_file = Label("//third_party:re2/re2.BUILD.bazel"),
        cmake_name = "Re2",
        bazel_to_cmake = {
            "include": [""],
        },
        cmake_target_mapping = {
            "//:re2": "re2::re2",
        },
    )
