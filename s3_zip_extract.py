#!/usr/bin/env python3
"""
Extract specific files from a ZIP archive on S3 using byte-range requests.
Reads only the central directory (end of file) and then fetches individual
files by offset — never downloads the full archive.
"""

import boto3
import io
import json
import os
import struct
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    return parsed.netloc, parsed.lstrip("/")


def get_object_size(s3, bucket: str, key: str) -> int:
    resp = s3.head_object(Bucket=bucket, Key=key)
    return resp["ContentLength"]


def read_range(s3, bucket: str, key: str, start: int, end: int) -> bytes:
    resp = s3.get_object(
        Bucket=bucket, Key=key,
        Range=f"bytes={start}-{end}"
    )
    return resp["Body"].read()


class S3ZipReader:
    """Read a ZIP file from S3 using only byte-range requests."""

    def __init__(self, s3_uri: str):
        parsed = urlparse(s3_uri)
        self.bucket = parsed.netloc
        self.key = parsed.path.lstrip("/")
        self.s3 = boto3.client("s3")
        self.size = get_object_size(self.s3, self.bucket, self.key)
        self._cd_entries: dict[str, tuple[int, int]] = {}  # filename -> (offset, comp_size)
        self._parse_central_directory()

    def _parse_central_directory(self):
        """Read the End-of-Central-Directory record and then the full central directory."""
        # Read last 64KB to find EOCD (handles most cases; ZIP64 needs more)
        tail_size = min(65536, self.size)
        tail = read_range(self.s3, self.bucket, self.key,
                          self.size - tail_size, self.size - 1)

        # Find EOCD signature (0x06054b50)
        eocd_sig = b"\x50\x4b\x05\x06"
        eocd_pos = tail.rfind(eocd_sig)
        if eocd_pos == -1:
            raise RuntimeError("Cannot find End of Central Directory record")

        eocd = tail[eocd_pos:]
        (_, _, _, _, total_entries_16, cd_size_32, cd_offset_32, _) = struct.unpack_from(
            "<4sHHHHIIH", eocd
        )

        total_entries = total_entries_16
        cd_size = cd_size_32
        cd_offset = cd_offset_32

        # Check for ZIP64
        if cd_offset == 0xFFFFFFFF or total_entries == 0xFFFF or cd_size == 0xFFFFFFFF:
            # Find ZIP64 EOCD locator
            z64_loc_sig = b"\x50\x4b\x06\x07"
            z64_loc_pos = tail.rfind(z64_loc_sig)
            if z64_loc_pos == -1:
                raise RuntimeError("ZIP64 EOCD locator not found")
            z64_eocd_offset = struct.unpack_from("<Q", tail, z64_loc_pos + 8)[0]

            # Read ZIP64 EOCD record (56 bytes)
            z64_eocd_data = read_range(self.s3, self.bucket, self.key,
                                       z64_eocd_offset, z64_eocd_offset + 63)
            # sig(4) + record_size(8) + ver_made(2) + ver_needed(2) + disk(4) + cd_disk(4)
            # + entries_this(8) + entries_total(8) + cd_size(8) + cd_offset(8)
            (_, _, _, _, _, _,
             _entries_this, total_entries, cd_size, cd_offset) = struct.unpack_from(
                "<4sQHHIIQQQQ", z64_eocd_data
            )

        print(f"ZIP central directory: {total_entries} entries, "
              f"CD size={cd_size / 1024 / 1024:.1f}MB, CD offset={cd_offset}")

        # Read the full central directory
        cd_data = read_range(self.s3, self.bucket, self.key,
                             cd_offset, cd_offset + cd_size - 1)

        # Parse central directory entries
        pos = 0
        cd_sig = b"\x50\x4b\x01\x02"
        count = 0
        while pos < len(cd_data):
            if cd_data[pos:pos+4] != cd_sig:
                break
            # Central directory file header: sig(4s) + ver_made(H) + ver_needed(H) +
            # flags(H) + method(H) + mod_time(H) + mod_date(H) + crc32(I) +
            # comp_size(I) + uncomp_size(I) + fname_len(H) + extra_len(H) +
            # comment_len(H) + disk_start(H) + int_attr(H) + ext_attr(I) + offset(I)
            (_, _, _, _, _, _, _, _crc,
             comp_size_32, _uncomp_size_32, fname_len, extra_len,
             comment_len, _, _, _, offset_32) = struct.unpack_from(
                "<4sHHHHHHIIIHHHHHII", cd_data, pos
            )
            header_size = 46
            filename = cd_data[pos + header_size:pos + header_size + fname_len].decode("utf-8", errors="replace")

            # Handle ZIP64 extra field
            uncomp_size_32 = struct.unpack_from("<I", cd_data, pos + 24)[0]
            local_offset = offset_32
            comp_size = comp_size_32
            if offset_32 == 0xFFFFFFFF or comp_size_32 == 0xFFFFFFFF or uncomp_size_32 == 0xFFFFFFFF:
                extra_data = cd_data[pos + header_size + fname_len:pos + header_size + fname_len + extra_len]
                ep = 0
                while ep < len(extra_data) - 3:
                    tag, sz = struct.unpack_from("<HH", extra_data, ep)
                    if tag == 0x0001:  # ZIP64 extended info
                        # Fields appear in order: uncompressed, compressed, offset
                        # but only for fields that are 0xFFFFFFFF in the CD entry
                        vals = []
                        vp = ep + 4
                        while vp + 7 < ep + 4 + sz:
                            vals.append(struct.unpack_from("<Q", extra_data, vp)[0])
                            vp += 8
                        vi = 0
                        if uncomp_size_32 == 0xFFFFFFFF and vi < len(vals):
                            vi += 1  # skip uncompressed size
                        if comp_size_32 == 0xFFFFFFFF and vi < len(vals):
                            comp_size = vals[vi]; vi += 1
                        if offset_32 == 0xFFFFFFFF and vi < len(vals):
                            local_offset = vals[vi]; vi += 1
                        break
                    ep += 4 + sz

            self._cd_entries[filename] = (local_offset, comp_size)
            pos += header_size + fname_len + extra_len + comment_len
            count += 1

        print(f"Parsed {count} entries from central directory")

    def list_files(self) -> list[str]:
        return list(self._cd_entries.keys())

    def extract_file(self, filename: str) -> bytes:
        """Extract a single file using a byte-range request."""
        if filename not in self._cd_entries:
            raise KeyError(f"File not found in archive: {filename}")

        local_offset, comp_size = self._cd_entries[filename]

        # Read local file header first (30 bytes + variable)
        local_header = read_range(self.s3, self.bucket, self.key,
                                  local_offset, local_offset + 29)
        fname_len = struct.unpack_from("<H", local_header, 26)[0]
        extra_len = struct.unpack_from("<H", local_header, 28)[0]
        data_offset = local_offset + 30 + fname_len + extra_len

        # Read the compressed data
        data = read_range(self.s3, self.bucket, self.key,
                          data_offset, data_offset + comp_size - 1)

        # Check compression method from local header
        compression = struct.unpack_from("<H", local_header, 8)[0]
        if compression == 0:  # stored
            return data
        elif compression == 8:  # deflated
            import zlib
            return zlib.decompress(data, -15)
        else:
            raise RuntimeError(f"Unsupported compression method: {compression}")


def main():
    s3_uri = sys.argv[1] if len(sys.argv) > 1 else \
        "s3://collabttt-732504523376-us-east-1-an/outputs/alistair/erdos-20260328-012101.zip"

    output_dir = sys.argv[2] if len(sys.argv) > 2 else "run_data"

    print(f"Reading ZIP central directory from {s3_uri}...")
    reader = S3ZipReader(s3_uri)

    all_files = reader.list_files()

    # Filter for the 4 JSON files the dashboard needs per epoch
    needed_suffixes = ("training.json", "sampler.json", "archive.json", "evaluation.json")
    target_files = [f for f in all_files if f.endswith(needed_suffixes)]

    print(f"\nFound {len(target_files)} dashboard-relevant files out of {len(all_files)} total:")
    for f in sorted(target_files)[:20]:
        print(f"  {f}")
    if len(target_files) > 20:
        print(f"  ... and {len(target_files) - 20} more")

    # Calculate total download size
    total_bytes = sum(reader._cd_entries[f][1] for f in target_files)
    print(f"\nTotal data to download: {total_bytes / 1024 / 1024:.1f}MB "
          f"(vs {reader.size / 1024 / 1024 / 1024:.1f}GB full archive)")

    # Extract in parallel
    os.makedirs(output_dir, exist_ok=True)

    def extract_and_save(filename: str) -> str:
        data = reader.extract_file(filename)
        out_path = os.path.join(output_dir, filename)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(data)
        return filename

    print(f"\nExtracting {len(target_files)} files with 8 parallel workers...")
    completed = 0
    failed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(extract_and_save, f): f for f in target_files}
        for future in as_completed(futures):
            fname = futures[future]
            try:
                future.result()
                completed += 1
                if completed % 10 == 0 or completed == len(target_files):
                    print(f"  [{completed}/{len(target_files)}] extracted")
            except Exception as e:
                failed.append((fname, str(e)))
                print(f"  FAILED: {fname}: {e}")

    print(f"\nDone! {completed} files extracted to {output_dir}/")
    if failed:
        print(f"  {len(failed)} failures:")
        for f, err in failed:
            print(f"    {f}: {err}")


if __name__ == "__main__":
    main()
