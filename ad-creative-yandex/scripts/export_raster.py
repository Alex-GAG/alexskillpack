#!/usr/bin/env python3
"""Crop and export an opaque ad at its native size or downsampled."""

import argparse
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageCms, ImageOps


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def load_artwork(source, size, srgb, crop=None):
    with Image.open(source) as original:
        if getattr(original, "n_frames", 1) != 1:
            raise ValueError("The source must be a single, composed frame.")
        image = ImageOps.exif_transpose(original)
        if crop is not None:
            left, top, right, bottom = crop
            if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                raise ValueError("Crop must be a non-empty rectangle inside the source.")
            image = image.crop(crop)

        width, height = size
        if image.width < width or image.height < height:
            raise ValueError(
                f"Source {image.width}x{image.height} is too small for {width}x{height}. "
                "Use a master at the target size or larger. Upscaling is disabled."
            )
        rounding = abs(image.width * height - image.height * width)
        if rounding > max(width, height):
            raise ValueError("Recompose the source for the target aspect ratio before exporting.")

        if "A" in image.getbands() or "transparency" in image.info:
            alpha = image.convert("RGBA").getchannel("A")
            if alpha.getextrema() != (255, 255):
                raise ValueError("Flatten the artwork onto its intended opaque background first.")

        profile = image.info.get("icc_profile")
        if profile:
            if image.mode not in {"RGB", "RGBA", "CMYK", "L", "LA", "LAB"}:
                image = image.convert("RGB")
            image = ImageCms.profileToProfile(image, io.BytesIO(profile), srgb, outputMode="RGB")
        else:
            image = image.convert("RGB")

        if image.size == size:
            return image

        return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)


def encode(image, image_format, srgb, max_bytes):
    if image_format == "PNG":
        options = [{"optimize": True}]
    else:
        options = [
            {"quality": quality, "subsampling": 0}
            for quality in (95, 92, 89, 86, 83, 80)
        ]

    smallest = None
    for settings in options:
        with io.BytesIO() as buffer:
            image.save(buffer, image_format, icc_profile=srgb.tobytes(), **settings)
            byte_count = buffer.tell()
            if byte_count <= max_bytes:
                return buffer.getvalue()
        smallest = byte_count if smallest is None else min(smallest, byte_count)

    raise ValueError(
        f"Could not export {image_format} within {max_bytes} bytes "
        f"at the allowed settings. Smallest result: {smallest} bytes."
    )


def write_new(destination, data):
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
            pending = Path(file.name)
            file.write(data)

        # Publish the fully written file and fail if the name was taken concurrently.
        os.link(pending, destination)
    finally:
        if pending is not None:
            pending.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="opaque master at the target size or larger")
    parser.add_argument("destination", type=Path, help="new JPEG or PNG at the requested size")
    parser.add_argument("--width", required=True, type=positive_int)
    parser.add_argument("--height", required=True, type=positive_int)
    parser.add_argument("--max-bytes", required=True, type=positive_int)
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="reviewed rectangle in source pixels after applying EXIF orientation",
    )
    args = parser.parse_args()

    formats = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
    image_format = formats.get(args.destination.suffix.lower())
    if image_format is None:
        parser.error("destination must end in .jpg, .jpeg or .png")

    try:
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        image = load_artwork(args.source, (args.width, args.height), srgb, args.crop)
        data = encode(image, image_format, srgb, args.max_bytes)
        write_new(args.destination, data)
    except (OSError, ValueError, ImageCms.PyCMSError) as error:
        parser.exit(1, f"Export failed: {error}\n")

    print(f"{args.destination} | {args.width}x{args.height} | {image_format} | {len(data)} bytes")


if __name__ == "__main__":
    main()
