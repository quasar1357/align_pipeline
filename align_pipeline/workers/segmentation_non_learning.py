import logging
import os

import numpy as np
from align_toolbox.foundation import image_io
from align_toolbox.segmentation.segmentation_tools import (
    get_segmentation_function,
    segment_image,
)
from joblib import Parallel, delayed, parallel_config

from align_pipeline import utils

logging.basicConfig(level=logging.INFO)


def segment_file(
    image_path,
    method,
    pixelsize,
    channels=None,
    is_stack=False,
    **kwargs,
):
    """Segment an image; returns (mask, TIFF metadata), or (None, None) on failure."""
    try:
        image = image_io.read_image(image_path, channels_to_keep=channels).squeeze()
        if not is_stack:
            mask = segment_image(
                image,
                method,
                pixelsize=pixelsize,
                is_stack=False,
                **kwargs,
            )
            metadata = None
        else:
            segmentation_function = get_segmentation_function(
                method,
                pixelsize=pixelsize,
                **{k: v for k, v in kwargs.items() if k != "n_jobs"},
            )
            with parallel_config(backend="loky", n_jobs=kwargs.get("n_jobs", -1)):
                results = Parallel()(
                    delayed(segmentation_function)(plane) for plane in image
                )
            mask = np.array(results)

            t_dim = kwargs.get("t_dim", 1)
            z_dim = kwargs.get("z_dim", 1)

            if t_dim > 1 and z_dim > 1:
                axes = "TZYX"
            elif t_dim > 1:
                axes = "TYX"
            elif z_dim > 1:
                axes = "ZYX"
            else:
                axes = "ZYX"  # Default to Z-stack

            metadata = {"axes": axes}

        return mask.astype(np.uint8), metadata
    except Exception as e:
        logging.error(f"Caught exception while segmenting {image_path}: {e}")
        return None, None


def segment_and_save(image_path, output_path, **kwargs):
    """One TIFF job: segment one image and write it."""
    mask, meta = segment_file(image_path, **kwargs)
    utils.save_images(
        [output_path], [mask], dict(compression="zlib", ome=True, metadata=meta)
    )


def main(input_pickle, output_pickle, block_config, config, n_jobs):
    """Main function."""
    block_config = utils.load_pickles(block_config)[0]
    config = utils.load_pickles(config)[0]
    input_files, output_files = utils.load_pickles(input_pickle, output_pickle)
    os.makedirs(os.path.dirname(output_files[0]), exist_ok=True)

    segmentation_channels = block_config["segmentation_channels"]
    segmentation_method = block_config["segmentation_method"]

    is_stack, (z_dim, t_dim) = image_io.check_if_stack(
        input_files[0][0], channels_to_keep=segmentation_channels
    )

    assert not (
        t_dim > 1 and z_dim > 1
    ), "4D images with both time and z dimensions are not supported yet."

    # zarr: create one output store per point here, once; images are then
    # computed in parallel and written here, by one process, shard by shard.
    is_zarr = image_io.is_zarr_ref(input_files[0][0])
    if is_zarr:
        frame_shape = image_io.spatial_shape(input_files[0][0])
        image_io.create_output_stores(
            [f[0] for f in input_files],
            output_files,
            frame_shape,
            np.uint8,
            "zyx" if len(frame_shape) == 3 else "yx",
            shard_size=utils.output_shard_size(
                input_files[0][0], config.get("zarr_shard_size")
            ),
        )
        input_files, output_files = utils.shard_order(input_files, output_files)

    kwargs = dict(
        method=segmentation_method,
        channels=segmentation_channels,
        is_stack=is_stack,
        pixelsize=block_config["pixelsize"],
        gaussian_filter_sigma=block_config["gaussian_filter_sigma"],
    )
    if is_stack:
        # planes are segmented in parallel, images one after another
        kwargs.update(n_jobs=n_jobs, z_dim=z_dim, t_dim=t_dim)
        if is_zarr:
            masks = (segment_file(f[0], **kwargs)[0] for f in input_files)
            utils.write_in_shards(output_files, masks)
        else:
            for f, out in zip(input_files, output_files):
                segment_and_save(f[0], out, **kwargs)
        return

    with parallel_config(backend="loky", n_jobs=n_jobs):
        if is_zarr:
            # zarr: parallel processes only segment; this process then writes
            # each shard once complete (one writer per store)
            results = Parallel(return_as="generator")(
                delayed(segment_file)(f[0], **kwargs) for f in input_files
            )
            utils.write_in_shards(output_files, (mask for mask, _ in results))
        else:
            # TIFF: each job segments and saves its own file
            Parallel()(
                delayed(segment_and_save)(f[0], out, **kwargs)
                for f, out in zip(input_files, output_files)
            )


if __name__ == "__main__":
    args = utils.basic_get_args()
    main(args.input, args.output, args.block_config, args.config, args.n_jobs)
