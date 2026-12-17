import pytest

from laplace.adapters.lmstudio import LMStudioAdapter
from laplace.model_ids import resolve_model_table
from laplace_serve.config import LaplacedConfig


@pytest.mark.parametrize(('table', 'expected'), [
    ({'pub/name:2': 1, 'pub/name': 2, 'name': 3, 'other/model': 4}, 1),
    ({'pub/name': 2, 'name': 3, 'other/model': 4}, 2),
    ({'name': 3, 'other/model': 4}, 3),
    ({'other/model:3': 4, 'other/model': 5, 'model': 6}, 4),
    ({'other/model': 5, 'model': 6}, 5),
    ({'model': 6}, 6),
    ({'another/id:4': 7}, 7),
    ({'another/id': 8}, 8),
    ({'id': 9}, 9),
])
def test_resolution_order(table, expected):
    assert resolve_model_table(table, 'pub/name:2', {
        'modelKey': 'other/model:3', 'identifier': 'another/id:4',
    }) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize('table', ['footprint', 'parallel', 'kv'])
async def test_adapter_legacy_normalized_match_wins(table):
    overrides = {'pub/name': 10, 'pub/name:2': 20, 'name': 30}
    if table == 'kv':
        overrides = {key: value * 1024 for key, value in overrides.items()}
    kwargs = {f'{table}_overrides' if table != 'kv' else 'kv_bytes_per_token_overrides': overrides}
    if table != 'footprint':
        kwargs['footprint_overrides'] = {'pub/name': 100}
    adapter = LMStudioAdapter(**kwargs)
    async def catalog(_):
        return None
    adapter._catalog_entry = catalog
    async def no_specs(*_):
        return None
    adapter._kv_specs = no_specs
    cost = await adapter.load_cost('pub/name:2', 1024)
    if table == 'footprint':
        assert cost.weights_mb == 20
    elif table == 'parallel':
        assert cost.parallel == 20
    else:
        assert cost.kv_mb == 80


@pytest.mark.asyncio
async def test_cold_uncatalogued_requests_bound_catalog_fetches(monkeypatch):
    config = LaplacedConfig(model_context={'listed': 4096})
    adapter = LMStudioAdapter()
    assert not config.unlisted_model_max_context and not adapter.warm_catalog
    now = [100.0]
    monkeypatch.setattr('laplace.adapters.lmstudio.time.monotonic', lambda: now[0])
    calls = []

    async def run(args, timeout):
        calls.append(args)
        return 0, '[]', ''

    adapter._run = run
    for _ in range(5):
        model = 'remote/missing'
        value = resolve_model_table(config.model_context, model)
        if value is None:
            value = resolve_model_table(config.model_context, model, await adapter._catalog_entry(model))
        assert value is None
    assert calls == [['ls', '--json']]
    now[0] += 5.1
    assert await adapter._catalog_entry(model) is None
    assert calls == [['ls', '--json'], ['ls', '--json']]


@pytest.mark.asyncio
@pytest.mark.parametrize('key', ['name', 'catalog/other', 'other', 'identified', 'catalog/identified:4'])
async def test_adapter_new_table_matches(key):
    entry = {'modelKey': 'catalog/other:3', 'identifier': 'catalog/identified:4'}
    adapter = LMStudioAdapter(footprint_overrides={key: 100}, parallel_overrides={key: 2},
                              kv_bytes_per_token_overrides={key: 1024})
    async def catalog(_):
        return entry
    async def no_specs(*_):
        return None
    adapter._catalog_entry = catalog
    adapter._kv_specs = no_specs
    cost = await adapter.load_cost('pub/name:2', 1024)
    assert (cost.weights_mb, cost.parallel, cost.kv_mb) == (100, 2, 2)
    assert await adapter.footprint_mb('pub/name:2') == 100


@pytest.mark.parametrize('table', ['model_context', 'model_footprint_mb', 'model_parallel', 'model_kv_bytes_per_token'])
@pytest.mark.parametrize('value', [0, '', False, [], 1, 'bad', [1]])
def test_non_table_integer_map_rejected(table, value):
    with pytest.raises(ValueError, match='must be a table'):
        LaplacedConfig.from_dict({table: value})
