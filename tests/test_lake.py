"""Tests of the Iceberg tables."""

import uuid
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path

import pytest

from spark_svdpp import lake_cli
from spark_svdpp.lake import Lake

pytestmark = pytest.mark.spark
NOON = datetime(2026, 1, 1, 12)
QUERY = Path(__file__).parent.parent / 'examples/top_k.sql'
numbers = count()


@pytest.fixture
def lake(spark):
    return Lake(spark, f'memory.test{next(numbers)}')


@pytest.fixture
def rustfs_lake(spark):
    """Return tables in the configured catalog, which is RustFS."""
    namespace = f'lake.test_{uuid.uuid4().hex}'
    lake = Lake(spark, namespace)
    yield lake
    for table in (lake.ratings, lake.movies, lake.runs, lake.top_k):
        spark.sql(f'DROP TABLE {table}')
    spark.sql(f'DROP NAMESPACE {namespace}')


@pytest.fixture
def run_cli(lake, monkeypatch):
    """Run the commands in the session and the namespace of the test."""
    monkeypatch.setattr(type(lake.spark), 'stop', lambda self: None)
    monkeypatch.setattr(lake_cli, 'Lake', lambda spark: lake)
    return lambda *argv: lake_cli.main(list(argv))


@pytest.fixture
def train(run_cli, lake, ratings):
    lake.import_ratings(ratings.selectExpr('*', "timestamp'2026-01-01' AS rated_at"))
    return lambda *argv: run_cli('train', '--epochs', '1', '--factors', '2', '--blocks', '2', *argv)


def batch(lake, *rows):
    """Return a batch from (user, item, rating, hours after noon) rows."""
    rows = [(u, i, r, NOON + timedelta(hours=hours)) for u, i, r, hours in rows]
    return lake.spark.createDataFrame(rows, 'u int, i int, r double, rated_at timestamp')


def contents(lake):
    rows = lake.spark.table(lake.ratings).collect()
    result = {(row.u, row.i): (row.r, (row.rated_at - NOON) / timedelta(hours=1)) for row in rows}
    assert len(rows) == len(result)
    return result


def n_snapshots(lake):
    return lake.spark.table(f'{lake.ratings}.snapshots').count()


def top_k(lake, user):
    """Return the result of the documented query."""
    query = QUERY.read_text().replace('lake.svdpp', lake.ratings.removesuffix('.ratings'))
    return lake.spark.sql(query.replace('196', str(user)).replace(';', ''))


def runs(lake):
    return {row.run_id: row for row in lake.spark.table(lake.runs).collect()}


def test_same_batch_again_adds_no_snapshot(lake):
    rows = batch(lake, (1, 1, 3.0, 0), (1, 2, 4.0, 0))
    assert [lake.import_ratings(rows), lake.import_ratings(rows)] == [2, 0]
    assert n_snapshots(lake) == 1


def test_import_changes_only_new_and_newer_ratings(lake):
    lake.import_ratings(batch(lake, (1, 1, 3.0, 1), (1, 2, 3.0, 1), (1, 3, 3.0, 1)))
    changes = batch(lake, (1, 1, 5.0, 2), (1, 2, 5.0, 0), (1, 3, 3.0, 1), (2, 1, 1.0, 0))
    assert lake.import_ratings(changes) == 2
    assert contents(lake) == {(1, 1): (5, 2), (1, 2): (3, 1), (1, 3): (3, 1), (2, 1): (1, 0)}


def test_late_rating_does_not_replace_a_repeated_score(lake):
    for score, hours in ((4.0, 1), (4.0, 3), (2.0, 2)):
        lake.import_ratings(batch(lake, (1, 1, score, hours)))
    assert contents(lake) == {(1, 1): (4, 3)}
    assert n_snapshots(lake) == 2


@pytest.mark.parametrize('scores', [(2.0, 5.0), (5.0, 2.0)])
@pytest.mark.parametrize('one_batch', [True, False])
def test_highest_score_wins_at_the_same_time(lake, scores, one_batch):
    rows = [(1, 1, score, 1) for score in scores]
    for part in [rows] if one_batch else [[row] for row in rows]:
        lake.import_ratings(batch(lake, *part))
    assert contents(lake) == {(1, 1): (5, 1)}


def test_latest_duplicate_in_a_batch_wins(lake):
    assert lake.import_ratings(batch(lake, (1, 1, 5.0, 0), (1, 1, 2.0, 2), (1, 1, 4.0, 1))) == 1
    assert contents(lake) == {(1, 1): (2, 2)}


def test_import_rejects_a_rating_without_time(lake):
    with pytest.raises(ValueError, match='1 rows'):
        lake.import_ratings(lake.spark.sql('SELECT 1 u, 1 i, 1D r, CAST(NULL AS timestamp) rated_at'))


def test_import_command(run_cli, lake, tmp_path):
    path = str(tmp_path / 'batch.parquet')
    batch(lake, (1, 2, 3.0, 0)).toDF('user', 'item', 'score', 'time').write.parquet(path)
    options = ['--user-col', 'user', '--item-col', 'item', '--rating-col', 'score', '--time-col', 'time']
    run_cli('import', path, *options)
    assert contents(lake) == {(1, 2): (3, 0)}


def titles(lake):
    return {row.i: row.title for row in lake.spark.table(lake.movies).collect()}


def test_import_movies_replaces_the_titles(run_cli, lake, tmp_path):
    path = tmp_path / 'u.item'
    for content, expected in (
        ('1|Old (1990)|01-Jan-1990||url|0|1\n9|Gone (1990)|||url|0|1\n', {1: 'Old (1990)', 9: 'Gone (1990)'}),
        ('1|"Q", Misérables, Les (1995)|01-Jan-1995||url|0|1\n', {1: '"Q", Misérables, Les (1995)'}),
    ):
        path.write_text(content, encoding='latin-1')
        run_cli('import-movies', str(path))
        assert titles(lake) == expected


@pytest.mark.parametrize('rows', ["(1, 'a'), (1, 'b')", "(1, 'a'), (2, NULL)", "(1, 'a'), (NULL, 'b')"])
def test_import_movies_rejects_bad_rows(lake, rows):
    with pytest.raises(ValueError, match='own item ID'):
        lake.import_movies(lake.spark.sql(f'SELECT * FROM VALUES {rows} AS t(i, title)'))
    assert titles(lake) == {}


def test_train_needs_ratings(run_cli):
    with pytest.raises(ValueError, match='import ratings first'):
        run_cli('train')


def test_train_reads_the_pinned_version(train, lake):
    old = lake.ratings_snapshot()
    n_users = lake.read_ratings(old).select('u').distinct().count()
    lake.import_ratings(batch(lake, (1, 1000, 5.0, 0)))
    train('--run-id', 'old', '--snapshot-id', str(old), '--test-fraction', '0.2')
    train('--run-id', 'new')
    recorded = runs(lake)
    assert recorded['old'].ratings_snapshot_id == old
    assert recorded['new'].ratings_snapshot_id == lake.ratings_snapshot() != old
    assert recorded['old'].test_rmse > 0 and recorded['new'].test_rmse is None
    users = lake.spark.table(lake.top_k).select('run_id', 'u').distinct().groupBy('run_id').count()
    assert dict(users.collect()) == {'old': n_users, 'new': n_users + 1}


def test_train_ignores_ratings_that_arrive_during_the_training(train, lake, monkeypatch):
    start, evaluate = lake.ratings_snapshot(), lake_cli.evaluate

    def import_and_evaluate(*args):
        lake.import_ratings(batch(lake, (1, 1000, 5.0, 0)))
        return evaluate(*args)

    monkeypatch.setattr(lake_cli, 'evaluate', import_and_evaluate)
    train('--run-id', 'a', '--test-fraction', '0.2')
    assert runs(lake)['a'].ratings_snapshot_id == start != lake.ratings_snapshot()
    assert lake.spark.table(lake.top_k).filter('u = 1').isEmpty()


def test_failed_run_is_invisible_until_it_is_retried(train, lake, monkeypatch):
    user = 5000
    train('--run-id', 'a', '--top-n', '3')
    visible = top_k(lake, user).collect()
    assert [row.rank for row in visible] == [1, 2, 3]

    def fail(run_id):
        raise RuntimeError('lost')

    with monkeypatch.context() as patch:
        patch.setattr(lake, 'mark_published', fail)
        with pytest.raises(RuntimeError, match='lost'):
            train('--run-id', 'b', '--top-n', '5')
    assert runs(lake)['b'].published_at is None
    assert not lake.spark.table(lake.top_k).filter("run_id = 'b'").isEmpty()
    assert top_k(lake, user).collect() == visible

    n_rows = lake.spark.table(lake.top_k).filter("run_id = 'a'").count()
    train('--run-id', 'b', '--top-n', '4')
    assert [row.rank for row in top_k(lake, user).collect()] == [1, 2, 3, 4]
    assert len(runs(lake)) == lake.spark.table(lake.runs).count() == 2
    assert lake.spark.table(lake.top_k).filter("run_id = 'a'").count() == n_rows


def test_published_run_cannot_be_replaced(train):
    train('--run-id', 'a')
    with pytest.raises(ValueError, match='already published'):
        train('--run-id', 'a')


def test_query_shows_titles_if_they_are_known(train, lake):
    train('--run-id', 'a', '--top-n', '2')
    first = lake.spark.table(lake.top_k).filter('u = 5000 AND rank = 1').first().i
    lake.import_movies(lake.spark.createDataFrame([(first, 'First (2000)')], 'i int, title string'))
    assert [(row.rank, row.title) for row in top_k(lake, 5000).collect()] == [(1, 'First (2000)'), (2, None)]


@pytest.mark.rustfs
def test_whole_flow_with_rustfs(rustfs_lake, monkeypatch, ratings):
    lake = rustfs_lake
    monkeypatch.setattr(type(lake.spark), 'stop', lambda self: None)
    monkeypatch.setattr(lake_cli, 'Lake', lambda spark: lake)
    train = ['train', '--epochs', '1', '--factors', '2', '--blocks', '2', '--run-id']
    first = ratings.selectExpr('*', "timestamp'2026-01-01' AS rated_at")
    assert [lake.import_ratings(first), lake.import_ratings(first)] == [ratings.count(), 0]
    assert n_snapshots(lake) == 1
    old = lake.ratings_snapshot()
    changed = first.filter('u = 5000').selectExpr('i', 'u', '6 - r AS r', "timestamp'2026-02-01' AS rated_at")
    assert lake.import_ratings(changed) == changed.count() > 0
    lake.import_movies(ratings.selectExpr('i', "concat('Movie ', i) AS title").distinct())

    lake_cli.main([*train, 'a', '--snapshot-id', str(old)])
    visible = top_k(lake, 5000).collect()
    assert [row.rank for row in visible] == list(range(1, 11))
    assert all(row.title.startswith('Movie ') for row in visible)
    with monkeypatch.context() as patch:
        patch.setattr(lake, 'mark_published', lambda run_id: None)
        lake_cli.main([*train, 'b'])
    assert top_k(lake, 5000).collect() == visible
    lake_cli.main([*train, 'b', '--top-n', '4'])
    assert len(top_k(lake, 5000).collect()) == 4
    assert runs(lake)['a'].ratings_snapshot_id == old != runs(lake)['b'].ratings_snapshot_id


def test_query_reads_only_the_latest_run(train, lake, capsys):
    train('--run-id', 'a')
    top_k(lake, 5000).explain()
    assert 'dynamicpruningexpression(run_id' in capsys.readouterr().out


def test_lookup_of_a_user_skips_files(lake):
    lake.spark.sql(f"ALTER TABLE {lake.top_k} SET TBLPROPERTIES ('write.target-file-size-bytes' = '20000')")
    rows = lake.spark.range(20000).selectExpr(
        'id % 2000 u', 'id i', 'rand(1) r_pred', 'int(id / 2000) + 1 rank'
    )
    lake.write_top_k('a', rows)
    files = lake.spark.table(f'{lake.top_k}.files').selectExpr('readable_metrics.u.*').collect()
    assert len(files) > 2
    assert sum(file.lower_bound <= 1000 <= file.upper_bound for file in files) <= 2
