Twin-tower stringing dataset
Built 4 October 2026 from the master data (Master Data.xlsx, Master_Data, cropped_master).

01_Excel
  Actual_runs_124.xlsx              124 printed runs: retraction speed (mm/s), retraction distance (mm),
                                    nozzle temperature (°C), quality label (0 to 3), stringing class.
                                    Sheets: Actual runs, Run key, 0.4 mm nozzle, Read me.
  Bootstrap_1000.xlsx               1,000 rows resampled with replacement from the 124 runs, stratified by label
                                    (153, 194, 234, 419 rows for labels 0 to 3), seed 20261004. Sheet Source runs gives the run behind
                                    every row.
  Retraction_events_labelled.xlsx   24,678 retractions logged by the printer in 123 runs, each with the label of
                                    its print. Temperature = hot-end reading at the retraction.

02_Images
  low/  4,521 frames      medium/  2,823 frames      high/  4,964 frames
  Cropped frames, 250 x 200 px, one per layer, named <run>_layer_<NNNN>.jpg; each takes the class of its print.
  image_index.csv: one row per frame (class, label, run, layer, upper_half, camera reading of the gap).

03_Code
  build_dataset.py rebuilds the folder: python build_dataset.py --data-root "<folder with Master Data.xlsx>"

Labels (Master Data.xlsx, Visual Perception column, sheet Severity_Rubric)
  0 none      zero visible strings
  1 light     at most 3 strings, all shorter than 5 mm
  2 moderate  4 to 10 strings, or any string of 5 to 15 mm
  3 severe    more than 10 strings, any string longer than 15 mm, or webbing
  Stringing class: low = 0 or 1, medium = 2, high = 3.
  Runs per class: low 43, medium 29, high 52.

Points to keep in mind
  - Bootstrap rows are copies of printed runs and add no new measurements. Keep all copies of one run (better, one recipe)
    in the same fold when training and testing.
  - 48 runs used other nozzles (0.3, 0.6, 0.8, 1.0 mm) and strung more at the same settings; the Run key sheet gives
    the nozzle, and the sheet 0.4 mm nozzle holds the 76 runs with the standard nozzle.
  - The three settings moved together across the slicer conditions, so their separate effects cannot be told apart.
  - Strings build up layer by layer: early frames of medium and high prints often show none yet (see upper_half and
    camera_reading in image_index.csv).
  - Retraction events: the last logged event of each run (a parsing artefact) is removed; run_043_G1_C2 has no event log.
