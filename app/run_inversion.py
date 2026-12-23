from collections import Counter
import copy
import os
import sys
import time
import logging
import multiprocessing as mp
import pprint
from datetime import datetime
import itertools
import shutil
from pathlib import Path

import numpy as np
import ray

from isofit.core.forward import ForwardModel
from isofit.core.geometry import Geometry
from isofit.inversion.inverse import Inversion
import isofit.utils.template_construction as tmpl
from isofit.configs import Config

from models import InversionData, OutputData, enforce_annotations
from isofit_config import InputConfig, FID, sensor_name_to_dt


logging.basicConfig(stream=sys.stdout, level=logging.DEBUG,
                    format="%(asctime)s - %(levelname)s - %(message)s")

# Thread limits for numpy/BLAS inside pool workers, so n_cores processes
# do not each start their own thread pool and oversubscribe the CPU.
_WORKER_THREAD_ENV = {
    'OMP_NUM_THREADS': '1',
    'OPENBLAS_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'VECLIB_MAXIMUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
}

# Per-worker state for the multiprocessing pool, set once per worker by
# _init_worker.
_worker_config = None
_worker_fm = None


def oe_inversion(config, fm,
                 rdn_data, loc_data, obs_data,
                 only_converged=True):
    """
    Band order is implicitly hard-coded:
    LOC:
        1 - Longitude
        2 - Latitude
        3 - Elevation
    OBS:
        1 - Path length
        2 - To sensor azimuth
        3 - to sensor zenith
        4 - To sun azimuth
        5 - To sun zenith
        6 - Solar phase
        7 - Slope
        8 - Aspect
        9 - Cos(i)
        10 - UTC time
    """
    geom = Geometry(
        loc=loc_data,
        obs=obs_data,
    )
    iv = Inversion(config, fm)
    try:
        x = iv.invert(rdn_data, geom)
    except ValueError:
        return ([-9999. for i in range(fm.nstate)],
                [-9999. for i in range(fm.nstate)])
    S_hat, K, G = iv.calc_posterior(x[-1], geom, rdn_data)
    posterior_uncertainty = np.sqrt(np.diag(S_hat))

    if only_converged:
        return x[-1, :], posterior_uncertainty
    else:
        return x, posterior_uncertainty


def _init_worker(config_dict):
    """
    Build the config and forward model inside each worker.

    The forward model cannot be pickled, and fork is unsafe on macOS, so
    each spawned worker rebuilds it. The LUT is already on disk by then,
    so this only loads it.
    """
    global _worker_config, _worker_fm
    _worker_config = Config(copy.deepcopy(config_dict))
    _worker_fm = ForwardModel(_worker_config)


def _invert_pixel(args):
    rdn, loc, obs = args
    return oe_inversion(_worker_config, _worker_fm, rdn, loc, obs)


def build_forward_model(config, n_cores):
    """Build the forward model (and its LUT) with ray, then shut ray down."""
    ray.init(num_cpus=n_cores, ignore_reinit_error=True)
    try:
        fm = ForwardModel(config)
    finally:
        ray.shutdown()
    return fm


def run_inversions(config_dict, rdn_data, loc_data, obs_data, n_cores):
    """Invert every pixel in a spawned multiprocessing pool."""
    n_pixels = len(rdn_data)
    log_every = max(1, n_pixels // 20)
    logging.info(f"Inverting {n_pixels} pixels on {n_cores} processes")

    # Spawned workers inherit os.environ at start; restore it afterwards
    # so later ray LUT builds are not limited to one thread.
    saved_env = {k: os.environ.get(k) for k in _WORKER_THREAD_ENV}
    os.environ.update(_WORKER_THREAD_ENV)
    t0 = time.time()
    results = []
    try:
        ctx = mp.get_context('spawn')
        with ctx.Pool(n_cores, initializer=_init_worker,
                      initargs=(config_dict,)) as pool:
            logging.info(f"Workers started in {time.time() - t0:.1f} s")
            tasks = zip(rdn_data, loc_data, obs_data)
            for i, res in enumerate(pool.imap(_invert_pixel, tasks), 1):
                results.append(res)
                if i % log_every == 0 or i == n_pixels:
                    elapsed = time.time() - t0
                    logging.info(f"  {i}/{n_pixels} pixels, "
                                 f"{elapsed:.1f} s, "
                                 f"{elapsed / i:.2f} s/pixel")
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    results = np.array(results)
    return results[:, 0, :], results[:, 1, :]


def most_common(values):
    return Counter(values).most_common(1)[0][0]


def parse_date(sensor, gid):
    dt, _ = sensor_name_to_dt(
        sensor,
        FID(sensor)(gid)
    )
    return datetime.strftime(dt, '%Y-%m-%d')


@enforce_annotations
def main(
    rdn_data: InversionData,
    longitude: InversionData,
    latitude: InversionData,
    elevation: InversionData,
    path_length: InversionData,
    sensor_azimuth: InversionData,
    sensor_zenith: InversionData,
    sun_azimuth: InversionData,
    sun_zenith: InversionData,
    solar_phase: InversionData,
    slope: InversionData,
    aspect: InversionData,
    cos_i: InversionData,
    utc_time: InversionData,
    surface_file_paths: InversionData,
    channelized_noise_paths: InversionData,
    parametric_noise_paths: InversionData,
    model_discrepancy_paths: InversionData,
    rdn_factors_paths: InversionData,
    wl: dict,
    fwhm: dict,
    sensor: InversionData,
    gid: InversionData,
    rundir: str,
    acquisition_dt: list = None,
    n_cores: int = 1,
    delete_all_files: bool = True,
    task_id: str = None,
    inp_batch_keys: list = ['gid'],
    emulator_base=None,
    noise_path=None,
    **kwargs
):
    """
    Not currently hooked up:
      - Specified surface prior file.
        How to pass this in? Could be directly as json
      - Alternative surface category (surface model)
      - Instrument and model uncertainty files
      - Need to double check 6c emulator (multipart transm) hookups.
        This was written with 3c sRTMnet.
      - Run-specific AOD bounds and width of h2o window after presolve

    acquisition_dt: one datetime per pixel (granule acquisition date + start
    time). When given it replaces parsing the date out of the granule id.
    """

    start_time = time.time()

    if task_id:
        rundir = Path(rundir) / task_id
    else:
        rundir = Path(rundir)

    # Check to make sure we know how to handle the provided batch keys
    valid_batch_keys = ['sensor', 'dt', 'gid']
    for key in inp_batch_keys:
        if key not in valid_batch_keys:
            raise ValueError(
                "Attempting to batch on an invalid key",
                f"Valid batch keys: {valid_batch_keys}"
            )

    # Parse the valid keys
    batch_keys = []
    if 'sensor' in inp_batch_keys:
        batch_keys.append(sensor)

    if 'dt' in inp_batch_keys:
        batch_keys.append(
            [dt.strftime('%Y-%m-%d') for dt in acquisition_dt] if acquisition_dt
            else list(itertools.starmap(
                parse_date,
                zip(sensor, gid)
            ))
        )

    if 'gid' in inp_batch_keys:
        batch_keys.append(gid)

    # Batch processing if batch keys are provided
    if len(batch_keys):
        iterator = itertools.groupby(
            enumerate(zip(*batch_keys)),
            key=lambda x: x[1]
        )
        batches = {}
        for key, group in iterator:
            batches.setdefault(key, []).extend([i for i, _ in group])

    # Bulk processing if not
    else:
        batches = {tuple(['all']): [i for i in range(len(gid))]}

    # Iterate over batches
    state_names = {}
    states = {}
    uncertainties = {}
    for batch, indexes in batches.items():
        batch_rundir = rundir / '_'.join(batch)
        # Batch input data
        batch_rdn_data = rdn_data[indexes].array()
        batch_longitude = longitude[indexes].array()
        batch_latitude = latitude[indexes].array()
        batch_elevation = elevation[indexes].array()
        batch_path_length = path_length[indexes].array()
        batch_sensor_azimuth = sensor_azimuth[indexes].array()
        batch_sensor_zenith = sensor_zenith[indexes].array()
        batch_sun_azimuth = sun_azimuth[indexes].array()
        batch_sun_zenith = sun_zenith[indexes].array()
        batch_solar_phase = solar_phase[indexes].array()
        batch_slope = slope[indexes].array()
        batch_aspect = aspect[indexes].array()
        batch_cos_i = cos_i[indexes].array()
        batch_utc_time = utc_time[indexes].array()
        batch_sensor = sensor[indexes]
        batch_gid = gid[indexes]
        batch_surface_paths = surface_file_paths[indexes]
        batch_channelized_noise = channelized_noise_paths[indexes]
        batch_parametric_noise = parametric_noise_paths[indexes]
        batch_model_discrepancy = model_discrepancy_paths[indexes]
        batch_rdn_factors = rdn_factors_paths[indexes]

        # Make the LUT config for the entire batch:
        # Sensor and gid: use most common
        # Data arrays: use np.mean
        agg = np.mean
        most_common_sensor = most_common(batch_sensor)
        most_common_dt = (
            most_common(acquisition_dt[i] for i in indexes)
            if acquisition_dt else None
        )
        batch_wl = np.array(wl[most_common_sensor])
        batch_fwhm = np.array(fwhm[most_common_sensor])

        input_config = InputConfig(
            rundir=batch_rundir,
            sensor=most_common_sensor,
            granule_id=most_common(batch_gid),
            elevation_data=agg(batch_elevation),
            sensor_zenith_data=agg(batch_sensor_zenith),
            sun_zenith_data=agg(batch_sun_zenith),
            sensor_azimuth_data=agg(batch_sensor_azimuth),
            sun_azimuth_data=agg(batch_sun_azimuth),
            path_length=agg(batch_path_length),
            utc_time=agg(batch_utc_time),
            wl=batch_wl,
            fwhm=batch_fwhm,
            surface_json_path=most_common(batch_surface_paths),
            n_cores=n_cores,
            channelized_uncertainty_file=most_common(
                batch_channelized_noise),
            parametric_noise_file=most_common(batch_parametric_noise),
            model_discrepancy_file=most_common(batch_model_discrepancy),
            emulator_base=emulator_base,
            acquisition_dt=most_common_dt,
            noise_path=noise_path,
        )

        # Assemble expected ISOFIT input format
        batch_loc_data = np.stack([
            batch_longitude,
            batch_latitude,
            batch_elevation,
        ], axis=1)

        batch_obs_data = np.stack([
            batch_path_length,
            batch_sensor_azimuth,
            batch_sensor_zenith,
            batch_sun_azimuth,
            batch_sun_zenith,
            batch_solar_phase,
            batch_slope,
            batch_aspect,
            batch_cos_i,
            batch_utc_time,
        ], axis=1)

        # Assume if rdn_factors exist, they are uniform across batch
        rdn_factors_file = most_common(batch_rdn_factors)
        if rdn_factors_file:
            rdn_factors = np.loadtxt(rdn_factors_file)
            assert len(rdn_factors) == len(batch_wl)
        else:
            rdn_factors = np.ones(len(batch_wl))

        batch_rdn_data *= rdn_factors[None, :]

        # PRESOLVE
        modtran_template_path = (
            input_config.config_root
            / (input_config.fid + "_h2o_tpl.json")
        )
        lut_directory = input_config.rundir / "lut_h2o"
        lut_directory.mkdir(exist_ok=True)

        presolve_dict = input_config.build(
            str(modtran_template_path),
            str(lut_directory),
            presolve=True,
            retrieve_co2=False,
            h2o_min=kwargs.get("h2o_min", 0.2),
            h2o_max=kwargs.get("h2o_max", 5.6),
            h2o_spacing=0.64,
        )
        logging.debug(pprint.pformat(presolve_dict, indent=1))

        presolve_config = Config(copy.deepcopy(presolve_dict))
        logging.info("Building presolve LUT, n_cores="
                     f"{presolve_config.implementation.n_cores}")
        fm = build_forward_model(presolve_config, n_cores)
        statevec = fm.statevec

        logging.info("Running presolve")
        batch_state, _ = run_inversions(
            presolve_dict,
            batch_rdn_data, batch_loc_data, batch_obs_data,
            n_cores
        )

        # Handle the presolve results
        h2o_idx = statevec.index('H2OSTR')
        h2o_est = batch_state[:, h2o_idx]
        p05 = np.percentile(h2o_est[h2o_est > kwargs.get("h2o_min", 0.2)], 2)
        p95 = np.percentile(h2o_est[h2o_est < kwargs.get("h2o_max", 5.6)], 98)

        margin = (p95 - p05) * 0.5
        h2o_spacing = 0.25
        h2o_min = max(min(p05 - margin, p05 - h2o_spacing), 0)
        h2o_max = min(max(p95 + margin, p95 + h2o_spacing), 6)

        # Main solve
        modtran_template_path = (
            input_config.config_root
            / (input_config.fid + "_modtran_tpl.json")
        )
        lut_directory = input_config.rundir / "lut_full"
        lut_directory.mkdir(exist_ok=True)

        main_kwargs = {
            **kwargs,
            "h2o_min": h2o_min,
            "h2o_max": h2o_max,
            "h2o_spacing": h2o_spacing,
            "aerosol_min": kwargs.get("aerosol_min", 0.05),
            "aerosol_max": kwargs.get("aerosol_max", 0.5),
        }
        main_dict = input_config.build(
            str(modtran_template_path),
            str(lut_directory),
            presolve=False,
            retrieve_co2=False,
            **main_kwargs
        )
        logging.debug(pprint.pformat(main_dict, indent=1))

        main_config = Config(copy.deepcopy(main_dict))
        logging.info("Building main solve LUT, n_cores="
                     f"{main_config.implementation.n_cores}")
        fm = build_forward_model(main_config, n_cores)
        statevec = fm.statevec

        logging.info("Running main solve")
        batch_state, batch_unc = run_inversions(
            main_dict,
            batch_rdn_data, batch_loc_data, batch_obs_data,
            n_cores
        )

        state_names[batch] = statevec
        states[batch] = batch_state
        uncertainties[batch] = batch_unc

        if delete_all_files:
            shutil.rmtree(input_config.rundir)

    output = OutputData(
        InversionData([[] for i in range(len(rdn_data))]),
        InversionData([[] for i in range(len(rdn_data))]),
        InversionData([[] for i in range(len(rdn_data))])
    )
    for key, idx in batches.items():
        for state, unc, i in zip(states[key], uncertainties[key], idx):
            output[i] = (
                state_names[key],
                [float(s) for s in state],
                [float(v) for v in unc],
            )

    runtime = round(time.time() - start_time, 2)
    logging.info(f"Batch completed in {runtime} seconds")

    return {
        'statevec': list(output.statevec),
        'solution': list(output.solution),
        'uncertainty': list(output.uncertainty),
        'runtime_seconds': runtime
    }
