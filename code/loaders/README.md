# Loaders

This directory contains two scripts which are used to generate the training datasets for the Mask R-CNN and Veto classifier.

`Dataset2.SceneTiler` excludes label geometries smaller than the greater of 25 native DEM pixels or 400 m² from object placement and rasterized training masks.
