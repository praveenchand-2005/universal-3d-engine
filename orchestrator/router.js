const PATH_PIPELINES = {
  PATH_A_SINGLE_IMAGE: [
    '01_input_validation', '02_preprocessing', '03_segmentation',
    '04_feature_extraction', '05_depth_calibration', '06_geometry_analysis',
    '07_point_cloud', '09_surface_reconstruction', '10_texture_reconstruction',
    '11_mesh_optimization', '12_export'
  ],
  PATH_B_MULTI_VIEW: [
    '01_input_validation', '02_preprocessing', '03_segmentation',
    '04_feature_extraction', '05_depth_calibration', '06_geometry_analysis',
    '07_point_cloud', '08_registration_fusion', '09_surface_reconstruction',
    '10_texture_reconstruction', '11_mesh_optimization', '12_export'
  ],
  PATH_C_LIDAR: [
    '01_input_validation', '07_point_cloud', '08_registration_fusion',
    '09_surface_reconstruction', '10_texture_reconstruction',
    '11_mesh_optimization', '12_export'
  ],
  PATH_D_VIDEO: [
    '01_input_validation', '02_preprocessing', '03_segmentation',
    '04_feature_extraction', '05_depth_calibration', '06_geometry_analysis',
    '07_point_cloud', '08_registration_fusion', '09_surface_reconstruction',
    '10_texture_reconstruction', '11_mesh_optimization', '12_export'
  ]
};

function resolvePipeline(inputType, maxStage = 12) {
  const stages = PATH_PIPELINES[inputType];
  if (!stages) throw new Error(`Unsupported input path: ${inputType}`);
  return stages.filter(s => parseInt(s.slice(0, 2), 10) <= maxStage);
}

module.exports = { resolvePipeline };
