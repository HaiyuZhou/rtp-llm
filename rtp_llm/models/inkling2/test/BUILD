py_test(
    name = "test_config_and_kv_cache",
    srcs = ["test_config_and_kv_cache.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "test_core_ops",
    srcs = ["test_core_ops.py"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_vision_and_dspark",
    srcs = ["test_vision_and_dspark.py"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_e2e_inkling2_loop",
    srcs = ["test_e2e_inkling2_loop.py"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)
