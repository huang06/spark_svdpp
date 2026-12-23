#!/bin/sh
# Create the bucket "lake", its Iceberg catalog and a user that can only read. This is safe to repeat.
set -eu
rc alias set rustfs http://rustfs:9000 "$RUSTFS_ACCESS_KEY" "$RUSTFS_SECRET_KEY"
rc bucket create --ignore-existing rustfs/lake
# rc has no command to turn a bucket into an Iceberg warehouse.
curl -fsS -X PUT --aws-sigv4 aws:amz:us-east-1:s3tables --user "$RUSTFS_ACCESS_KEY:$RUSTFS_SECRET_KEY" \
    -o /dev/null http://rustfs:9000/iceberg/v1/buckets/lake
rc admin user add rustfs "$READER_ACCESS_KEY" "$READER_SECRET_KEY"
rc admin policy create rustfs lake-reader /setup/reader.json
rc admin policy attach rustfs lake-reader --user "$READER_ACCESS_KEY"
