# python evaluate_stls.py ./input_STLs/CustomM16Screw.stl ./output_S2/S2_CustomM16Screw.stl --global-method layer --voxel-pitch 1.0 --layer-height 0.2;
# python evaluate_stls.py ./input_STLs/Cube_30_30_6.stl ./output_S2/S2_Cube_30_30_6.stl --global-method layer --voxel-pitch 1.0 --layer-height 0.2;
# python evaluate_stls.py ./input_STLs/Bunny_Supports_MeshMixer.stl ./output_S2/S2_Bunny_Supports_MeshMixer.stl --global-method layer --voxel-pitch 1.0 --layer-height 0.2;
# python evaluate_stls.py ./input_STLs/nut_6x9.stl ./output_S2/S2_nut_6x9.stl --global-method layer --voxel-pitch 1.0 --layer-height 0.2;
# python evaluate_stls.py ./input_STLs/bolt_25x8.stl ./output_S2/S2_bolt_25x8.stl --global-method layer --voxel-pitch 1.0 --layer-height 0.2;
# python evaluate_stls.py ./input_STLs/Pyramid.stl ./output_S2/S2_Pyramid.stl --global-method layer --voxel-pitch 1.0 --layer-height 0.2;
# python evaluate_stls.py ./input_STLs/Test_Artifact.STL ./output_S2/S2_Test_Artifact.stl --global-method layer --voxel-pitch 1.0 --layer-height 0.2;



# python evaluate_gcode.py ./GroundTruth_Gcode/CustomM16Screw_PLA_ENDER3.gcode ./output_G1/G1_CustomM16Screw_PLA_ENDER3.gcode --resolution 0.1 --line-width 0.45
python evaluate_gcode.py ./GroundTruth_Gcode/bolt_25x8_PLA_ENDER3.gcode ./output_G1/G1_bolt_25x8_PLA_ENDER3.gcode --resolution 0.1 --line-width 0.45
python evaluate_gcode.py ./GroundTruth_Gcode/nut_6x9_PLA_ENDER3.gcode ./output_G1/G1_nut_6x9_PLA_ENDER3.gcode --resolution 0.1 --line-width 0.45
python evaluate_gcode.py ./GroundTruth_Gcode/Bunny_Supports_MeshMixer_PLA_ENDER3.gcode ./output_G1/G1_Bunny_Supports_MeshMixer_PLA_ENDER3.gcode --resolution 0.1 --line-width 0.45
python evaluate_gcode.py ./GroundTruth_Gcode/Cube_30_30_6_PLA_ENDER3.gcode ./output_G1/G1_Cube_30_30_6_PLA_ENDER3.gcode --resolution 0.1 --line-width 0.45
python evaluate_gcode.py ./GroundTruth_Gcode/Test_Artifact_PLA_ENDER3.gcode ./output_G1/G1_Test_Artifact_PLA_ENDER3.gcode --resolution 0.1 --line-width 0.45
# python evaluate_gcode.py ./GroundTruth_Gcode/Pyramid_PLA_ENDER3.gcode ./output_G1/G1_Pyramid_PLA_ENDER3.gcode --resolution 0.1 --line-width 0.45