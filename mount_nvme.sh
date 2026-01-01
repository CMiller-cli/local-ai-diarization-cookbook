#!/bin/bash

MOUNT_POINT="/data"

# Find the available NVMe device
NVME_DEVICE=$(lsblk -dpn -o NAME,TYPE | awk '$2=="disk"{print $1}' | grep -m1 "nvme1")

# Check if the NVMe device exists
if [ -n "$NVME_DEVICE" ]; then
  # Format the NVMe device with XFS (if not already formatted)
  if ! xfs_info $NVME_DEVICE > /dev/null 2>&1; then
    mkfs -t xfs $NVME_DEVICE
  fi

  # Create the mount point directory if it doesn't exist
  mkdir -p $MOUNT_POINT

  # Mount the NVMe device to the mount point
  mount $NVME_DEVICE $MOUNT_POINT
else
  echo "No NVMe device found."
fi

setfacl -m u:ubuntu:rwx /data