import os
from pathlib import Path
import subprocess
from dataclasses import replace
from typing import Any

import rasterio as rio 

import scd.inference.system as system
import scd.inference.config as config
from scd.inference.deployer import Deployer


class SCDModel():
    """Main entry point for inference: resolves the DEM, configures a Deployer, runs it and saves the outputs.

    MaskRCNN_model_state: detector checkpoint with 'model_state_dict' and 'norm_stats'.
    dem_path: DEM raster, or a directory of .tif tiles to mosaic into merged.tif.
    device: 'cpu' or 'cuda'.
    resolutions: resolutions in metres to run at.
    out_path: output directory.
    veto_model_state: veto checkpoint, required if to_veto is True.
    hyperparams: overrides for DeployConfig fields.
    run_name: name written to covered_bounds.txt.
    to_veto: whether to apply the veto classifier.
    requested_returns: must include 'predictions', 'transform' and 'crs'. Add 'unvetoed' for the merged map from before the veto.
    """

    def __init__(
        self,
        MaskRCNN_model_state: dict[str, Any],
        dem_path: Path,
        device: str,
        resolutions: list[float],
        out_path: Path,
        veto_model_state: dict[str, Any] | None = None,
        hyperparams: dict[str, Any] | None = None,
        run_name: str | None = None,
        to_veto: bool = True,
        requested_returns: set[str] | None = None) -> None:
        """Configure an inference run.

        Args:
            MaskRCNN_model_state: Detector checkpoint and normalization data.
            dem_path: DEM raster or directory of tiles to mosaic.
            device: Inference device, such as ``"cpu"`` or ``"cuda"``.
            resolutions: Search resolutions in metres.
            out_path: Directory for prediction outputs.
            veto_model_state: Optional veto checkpoint.
            hyperparams: Overrides for deployment configuration fields.
            run_name: Name recorded in output metadata.
            to_veto: Whether to apply the veto classifier.
            requested_returns: Prediction products to retain and save.
        """

        if to_veto and veto_model_state is None:
            raise ValueError("to_veto is True but no veto_model_state was given.")
        
        self.MaskRCNN_model_state = MaskRCNN_model_state
        self.veto_model_state = veto_model_state
        self.device = device
        self.resolutions = resolutions
        self.out_path = out_path
        self.run_name = run_name
        self.to_veto = to_veto

        system.init() # gets capability of the system to ensure machine resources are being utilised.

        # config needs the resolved DEM path and its nodata value, so it is
        # initialised after the DEM has been found/merged.
        self.dem_path = self._resolve_data_source(dem_path)
        self.deployer = self._create_deployer(hyperparams, requested_returns)



    def set_params(self, **params: Any) -> None:
        """Override deployment settings and rebuild the deployer.

        Args:
            **params: Deployment configuration fields to replace.

        Returns:
            None.
        """
        self.deployer.cleanup() # the old deployer's temporary files are no longer needed
        self.config = replace(self.config, **params)
        config.use(self.config)
        self.deployer = Deployer(self.MaskRCNN_model_state, self.veto_model_state)

    def predict(self) -> dict[str, Any]:
        """Run inference, save the requested outputs and append run metadata to covered_bounds.txt.

        Returns:
            Deployer results after saving; the predictions raster is removed
            after polygonization.
        """

        print('Running SCD model prediction...')

        try:
            results = self.deployer.sweep()
            print(f'Saving results to {self.out_path}...')
            self.deployer.save_predictions(results, self.out_path)
            with open(self.out_path / "covered_bounds.txt", "a") as f:
                f.write(f"Run: {self.run_name}\n")
                f.write(f"Bounds of DEM: {self.DEM_bounds}\n")
                f.write(f"CRS of DEM: {self.DEM_crs}\n")
                f.write(f"Tiles used: {', '.join(self.tiles_names)}\n")
        finally:
            self.deployer.cleanup()  # remove scratch and tempfiles after use

        return results

    # Private
    def _create_deployer(
        self,
        hyperparams: dict[str, Any] | None,
        requested_returns: set[str] | None) -> Deployer:
        """Initialise the config and build a Deployer."""

        config.init(
            dem_path=self.dem_path,
            resolutions=tuple(self.resolutions),
            device=self.device,
            nodata=self.NODATA if self.NODATA is not None else -9999,
            to_veto=self.to_veto,
            **(hyperparams or {}),
            requested_returns=requested_returns)
        
        self.config = config.get()
        return Deployer(self.MaskRCNN_model_state, self.veto_model_state)

    def _resolve_data_source(self, dem_path: Path) -> Path:
        """Return the DEM path, mosaicking first if given a directory."""

        if os.path.isfile(dem_path):
            with rio.open(dem_path) as src:
                self.NODATA = src.nodata
                self.DEM_bounds = src.bounds
                self.DEM_crs = src.crs
                self.tiles_names = [Path(dem_path).name]
            return dem_path
        elif os.path.isdir(dem_path):
            return self._build_dem(dem_path)
        else:
            raise TypeError('Please input a valid file or directory as a PosixPath')

    def _build_dem(self, dem_dir: str | Path) -> Path:
        """Mosaic every .tif in dem_dir into merged.tif with gdalwarp and return its path."""

        dem_dir = Path(dem_dir)

        paths = list(dem_dir.glob("*.tif"))
        if not paths:
            raise FileNotFoundError(f"No .tif files found in {dem_dir}.")
        if 'merged.tif' in [p.name for p in paths]:
            raise FileExistsError(f"merged.tif already exists in {dem_dir}. Please remove it or choose a different directory.")

        print(f"Building DEM from directory: {dem_dir}")
        self.tiles_names = [p.name for p in paths]

        with rio.open(paths[0]) as src:
            src_nodata = src.nodata

        cmd = ["gdalwarp"]
        if src_nodata is not None:
            cmd += ["-srcnodata", str(src_nodata)]
        cmd += [
            "-dstnodata", "-9999",
            "-co", "COMPRESS=LZW",
            "-co", "TILED=YES",
            "-of", "GTiff",
            "-co", "BIGTIFF=YES",
            *[str(p) for p in paths],
            str(dem_dir / "merged.tif")
        ]
        subprocess.run(cmd, check=True)

        # merged raster is written with -9999 as nodata
        self.NODATA = -9999

        with rio.open(dem_dir / "merged.tif") as src:
            self.DEM_bounds = src.bounds
            self.DEM_crs = src.crs
        output_path = dem_dir / "merged.tif"


        return output_path