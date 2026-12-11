# Copyright 2026 The TensorStore Authors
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
        name = "grpc_proto",
        sha256 = "6aaa807572edfe307eaddc15161ce684d02d054e3fca36b38993efc85575ddfa",
        strip_prefix = "grpc-proto-dd549fc4ed04b60b0fdd3866b82ef0a7c87c6e4f",
        urls = mirror_url("https://github.com/grpc/grpc-proto/archive/dd549fc4ed04b60b0fdd3866b82ef0a7c87c6e4f.tar.gz"),  # master(2026-12-09)
        cmake_name = "grpc_proto",
        bazel_to_cmake = {
            "args": [
                "--target=" + t + s
                for t in _PROTOS
                for s in _SUFFIXES
            ],
        },
    )

_PROTOS = [
    "//:alts_handshaker_proto",
    "//:channelz_proto",
    "//:grpclb_load_balancer_proto",
    "//:grpclb_load_reporter_proto",
    "//:health_proto",
    "//:reflection_proto",
    "//:reflection_proto_deprecated",
    "//:rls_config_proto",
    "//:rls_proto",
]

_SUFFIXES = [
    "",
    "__upb_library",
    "__upbdefs_library",
    "__minitable_library",
]
