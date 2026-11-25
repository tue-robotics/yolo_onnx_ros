#pragma once

#include "yolo_onnx_ros/yolo_inference.hpp"
#include "yolo_onnx_ros/config.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Uncomment the following line to enable additional logging output for debugging purposes.
// #define LOGGING

#if defined(YOLO_ONNX_ROS_TENSORRT_ENABLED) && YOLO_ONNX_ROS_TENSORRT_ENABLED
#include <yolos/tasks/detection.hpp>
#endif

namespace YOLO
{
    enum class Backend
    {
        kOnnx,
        kTensorRT,
    };
}

class YoloWrapper
{
public:
    YOLO::Backend backend;
    /// Class names — may be empty if the model ships without a labels file (e.g. YOLO26).
    std::vector<std::string> classes;

    std::unique_ptr<YOLO_V8> onnxDetector;  ///< Active when backend == kOnnx

#if defined(YOLO_ONNX_ROS_TENSORRT_ENABLED) && YOLO_ONNX_ROS_TENSORRT_ENABLED
    std::unique_ptr<yolos::det::YOLODetector> trtDetector;  ///< Active when backend == kTensorRT
#endif

    /// Minimum confidence of a TensorRT detection (the ONNX backend keeps its threshold in DL_INIT_PARAM)
    float trtConfidenceThreshold = 0.4f;

    YoloWrapper() : backend(YOLO::Backend::kOnnx) {}
};

/// @brief Initialize a YOLO detector for the requested backend.
/// Class names are loaded from coco.yaml (ONNX) or coco.names (TRT) when present
/// in the model directory; if absent the wrapper's classes vector stays empty.
/// @param confidence_threshold Minimum confidence of a detection; when not given, each backend keeps its default
/// (ONNX 0.1, TensorRT 0.4).
std::tuple<YoloWrapper, DL_INIT_PARAM> Initialize(const std::filesystem::path& model_filename,
                                                   YOLO::Backend backend = YOLO::Backend::kOnnx,
                                                   std::optional<float> confidence_threshold = std::nullopt);

/// @brief Run YOLO detection. Returns DL_RESULT regardless of active backend.
std::vector<DL_RESULT> Detector(YoloWrapper& wrapper, const cv::Mat& img);

int ReadYaml(const std::filesystem::path& filename, std::unique_ptr<YOLO_V8>& p);
