"""Run the FP32 swapper at a smaller internal resolution, in memory only."""


def compact_model(path, size):
    import onnx
    from onnx import helper, TensorProto

    if size not in (64, 96):
        raise ValueError("Expected 64 or 96")
    model = onnx.load(path)
    graph = model.graph
    # Keep InsightFace's 128px landmark alignment and the paste mask unchanged.
    if (model.opset_import[0].version != 11 or
            graph.input[0].name != "target" or graph.output[0].name != "output" or
            graph.node[-1].output[0] != "output"):
        raise ValueError("Unsupported INSwapper graph")
    del graph.value_info[:]
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == "target":
                node.input[index] = "compact_target"
    graph.node[-1].output[0] = "compact_output"

    def resize(src, dst, scale):
        # Keep the embedding matrix last for InsightFace.
        graph.initializer.insert(0, helper.make_tensor(
            dst + "_scale", TensorProto.FLOAT, [4], [1, 1, scale, scale]))
        return helper.make_node(
            "Resize", [src, "compact_roi", dst + "_scale"], [dst],
            mode="linear", coordinate_transformation_mode="half_pixel")

    graph.initializer.insert(0, helper.make_tensor(
        "compact_roi", TensorProto.FLOAT, [0], []))
    graph.node.insert(0, resize("target", "compact_target", size / 128))
    graph.node.append(resize("compact_output", "output", 128 / size))
    return model.SerializeToString()


def load_compact_swapper(path, size):
    import onnxruntime as ort
    from insightface.model_zoo.inswapper import INSwapper

    session = ort.InferenceSession(compact_model(path, size), providers=[
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("Compact mode requires CUDA")
    return INSwapper(model_file=path, session=session)
