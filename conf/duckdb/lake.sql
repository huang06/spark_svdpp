-- Attach the catalog "lake" when DuckDB starts. The first start downloads the extensions.
.output /dev/null
INSTALL httpfs;
INSTALL iceberg;
CREATE SECRET lake (
    TYPE s3, KEY_ID getenv('AWS_ACCESS_KEY_ID'), SECRET getenv('AWS_SECRET_ACCESS_KEY'),
    REGION 'us-east-1', ENDPOINT 'rustfs:9000', URL_STYLE 'path', USE_SSL false
);
ATTACH 'lake' AS lake (
    TYPE iceberg, URI 'http://rustfs:9000/iceberg', SECRET 'lake', READ_ONLY,
    AUTHORIZATION_TYPE 'sigv4', SIGV4_REGION 'us-east-1', SIGV4_SERVICE 's3tables', ACCESS_DELEGATION_MODE 'none'
);
.output
