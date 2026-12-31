import pickle
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Callable

import nbclient.exceptions
import pytest

import mitosis
from mitosis import _db
from mitosis import _disk
from mitosis import unpack
from mitosis._strings import cleanstr
from mitosis._strings import StrictlyReproduceableDict
from mitosis._strings import StrictlyReproduceableList
from mitosis._typing import ExpStep
from mitosis._typing import Parameter
from mitosis.tests import mock_paper
from mitosis.tests import mock_part1
from mitosis.tests import mock_part2


@pytest.mark.parametrize("extension", ["ipynb", "html"])
@pytest.mark.parametrize("variant", ["step-data/run", r"step-C:\data\run"])
def test_variant_path_in_output_name(tmp_path, variant, extension):
    filename = mitosis._create_filename(variant, False, 1, "abc123", extension)
    assert "/" not in filename and "\\" not in filename and ":" not in filename
    assert (tmp_path / filename).parent == tmp_path
    assert filename.endswith(f"_1_abc123.{extension}")


def test_output_names_distinguish_literal_escape_sequences():
    def name(variant):
        return mitosis._create_filename(variant, True, 1, "abc123", "ipynb")

    assert name("step-a/b") != name("step-a%2Fb")
    assert name("step-a+b") == "trial_step-a+b_1_abc123debug.ipynb"


def mock_callable():
    pass


class MockContainer:
    a: list[Callable]

    def __init__(self, a):
        self.a = a


def test_custom_container():
    fakeobj = MockContainer([mock_callable])
    assert "0x" not in cleanstr(fakeobj)


def test_str_int_str():
    assert "'" in cleanstr("1") or '"' in cleanstr("1")
    assert "'" not in cleanstr(1) and '"' not in cleanstr(1)


def test_reproduceable_dict():
    mydict = StrictlyReproduceableDict(**{"1": print})
    assert str(mydict) == r"{'1': <builtin_function_or_method builtins.print>}"


def test_reproduceable_list():
    mylist = StrictlyReproduceableList([1, print])
    assert str(mylist) == r"[1, <builtin_function_or_method builtins.print>]"


def test_unreproduceable_list():
    # test function in a local closure
    with pytest.raises(ValueError):
        str(StrictlyReproduceableList([1, lambda x: 1]))


def test_reproduceable_list_of_strs():
    mylist = StrictlyReproduceableList(["a"])
    assert str(mylist) == r"['a']"


def test_reproduceable_dict_of_strs():
    mylist = StrictlyReproduceableDict({"a": "b"})
    assert str(mylist) == r"{'a': 'b'}"


def test_nested_reproduceable_classes():
    mylist = StrictlyReproduceableList([print])
    mylist = StrictlyReproduceableList([mylist])
    mydict = StrictlyReproduceableDict(a=mylist)
    mydict = StrictlyReproduceableDict(b=mydict)
    result = str(mydict)
    assert result == r"{'b': {'a': [[<builtin_function_or_method builtins.print>]]}}"


def mock_global_f():
    pass


mock_global_f.__module__ = "__main__"


def test_unreproduceable_dict():
    # test function in a local closure
    def mock_local_f():
        pass

    with pytest.raises(ImportError):
        str(StrictlyReproduceableDict(**{"1": mock_local_f}))

    # test function defined in __main__
    mock_global_f.__module__ = "__main__"
    with pytest.raises(ImportError):
        str(StrictlyReproduceableDict(**{"1": mock_global_f}))
    mock_global_f.__module__ = __name__

    # test unimportable module
    newmod = ModuleType("_mockmod")
    setattr(newmod, "mock_global_f", mock_global_f)
    mock_global_f.__module__ = newmod.__name__
    with pytest.raises(ImportError):
        str(StrictlyReproduceableDict(**{"1": mock_global_f}))
    mock_global_f.__module__ = __name__

    # test module missing name
    newmod = ModuleType("_mockmod")
    mock_global_f.__module__ = newmod.__name__
    sys.modules["_mockmod"] = newmod
    with pytest.raises(ImportError):
        str(StrictlyReproduceableDict(**{"1": mock_global_f}))
    mock_global_f.__module__ = __name__
    sys.modules.pop("_mockmod")

    # test lambda function
    with pytest.raises(ValueError):
        str(StrictlyReproduceableDict(**{"1": lambda x: 1}))


def test_id_variant_iteration(tmp_path):
    variant_name = "low-noise"
    eng, trials_tb = _db.create_trials_db_eng(tmp_path / "test.db", "trials_foo")
    result = _db._id_variant_iteration(eng, trials_tb, variant_name)
    expected = 0
    assert result == expected
    _db.record_start_in_db(trials_tb, eng, variant_name, 0, "non-commit")
    result = _db._id_variant_iteration(eng, trials_tb, variant_name)
    expected = 1
    assert result == expected


def test_verify_variant_name(fake_lookup_param, tmp_path):
    # First call creates table, second call sees it exists and changes nothing
    _db._init_variant_table(tmp_path / "temp.db", "foo", fake_lookup_param)
    _db._verify_variant_name(tmp_path / "temp.db", "foo", fake_lookup_param)
    _db._verify_variant_name(tmp_path / "temp.db", "foo", fake_lookup_param)
    bad_param = Parameter(fake_lookup_param.var_name, fake_lookup_param.arg_name, None)
    with pytest.raises(RuntimeError, match="Parameter"):
        _db._verify_variant_name(tmp_path / "temp.db", "foo", bad_param)


@pytest.fixture
def fake_eval_param():
    return mitosis.Parameter("1", "seed", 1, evaluate=True)


@pytest.fixture
def fake_lookup_param():
    return mitosis.Parameter("test", "foo", 2, evaluate=False)


@pytest.fixture()
def mock_steps():
    return [
        # fmt: off
        ExpStep(
            "foo",
            mock_part1.Klass.gen_data, "mitosis.tests.mock_part1:Klass.gen_data",
            mock_paper.data_config, "mitosis.tests.mock_paper:data_config",
            None,
            [
                Parameter("test", "length", 5, evaluate=False),
                Parameter("True", "extra", True, evaluate=True),
            ],
            []
        ),
        ExpStep(
            "bar",
            mock_part2.fit_and_score, "mitosis.tests.mock_part2:fit_and_score",
            mock_paper.meth_config, "mitosis.tests.mock_paper:meth_config",
            None,
            [
                Parameter("test", "metric", "len", evaluate=False),
            ],
            []
        )
        # fmt: on
    ]


def test_mock_experiment(mock_steps, tmp_path):
    exp_key = mitosis.run(
        mock_steps,
        debug=True,
        trials_folder=tmp_path,
    )
    data = mitosis.load_trial_data(exp_key, trials_folder=tmp_path)
    assert len(data[0]["data"]) == 5
    params = mitosis._load_trial_params(exp_key, step=0, trials_folder=tmp_path)
    assert params == {"length": 5, "extra": True}
    metadata = mitosis._disk.locate_trial_folder(exp_key, trials_folder=tmp_path)
    assert (metadata / "experiment").resolve().exists()


@pytest.fixture
def nothing_step():
    # fmt: off
    return ExpStep(
        "nothing",
        mock_part1.do_nothing, "mitosis.tests.mock_part1:do_nothing",
        mock_paper.lookup_default, "mitosis.tests.mock_paper:lookup_default",
        None,
        [],
        []
    )
    # fmt: on


@pytest.mark.clean
def test_variant_redefinition_disallowed(nothing_step, tmp_path):
    # GH 56
    chg_param1 = Parameter("foo_a", "foo", "a", evaluate=False)
    chg_param2 = Parameter("foo_a", "foo", "b", evaluate=False)
    nothing_step.args.append(chg_param1)
    mitosis.run([nothing_step], trials_folder=tmp_path)
    nothing_step.args.pop(0)
    nothing_step.args.append(chg_param2)
    with pytest.raises(RuntimeError, match="stored with different values"):
        mitosis.run([nothing_step], trials_folder=tmp_path)


def test_load_results_order(tmp_path):
    exp_key = "test_results"
    (tmp_path / exp_key).mkdir()
    filename1 = "results1.dill"
    filename2 = "results0.dill"
    with open(tmp_path / exp_key / filename1, "wb") as f1:
        pickle.dump("second", f1)
    with open(tmp_path / exp_key / filename2, "wb") as f2:
        pickle.dump("first", f2)
    result = mitosis.load_trial_data(exp_key, trials_folder=tmp_path)
    expected = ["first", "second"]
    assert result == expected


def test_mod_metadata_debug(mock_steps, tmp_path):
    hexstr = mitosis.run(
        mock_steps,
        debug=True,
        trials_folder=tmp_path,
    )
    trial_folder = _disk.locate_trial_folder(hexstr, trials_folder=tmp_path)
    with open(trial_folder / "experiment.log", "r") as f:
        log_str = "\n".join(f.readlines())
    assert len(re.findall("This is run every time", log_str)) == 1
    assert len(re.findall("This is run in debug mode only", log_str)) == 1
    with open(trial_folder / "config.txt") as f:
        config_lines = f.readlines()
    config_params = [eval(line) for line in config_lines]
    passed_params = [{p.arg_name: p.vals for p in step.args} for step in mock_steps]
    assert config_params == passed_params


@pytest.mark.clean
def test_mod_metadata(mock_steps, tmp_path):
    hexstr = mitosis.run(
        mock_steps,
        debug=False,
        trials_folder=tmp_path,
    )
    trial_folder = _disk.locate_trial_folder(hexstr, trials_folder=tmp_path)
    with open(trial_folder / "experiment.log", "r") as f:
        log_str = "\n".join(f.readlines())
    assert len(re.findall("This is run every time", log_str)) == 1
    assert len(re.findall("This is run in debug mode only", log_str)) == 0
    with open(trial_folder / "config.txt") as f:
        config_lines = f.readlines()
    config_params = [eval(line) for line in config_lines]
    passed_params = [{p.arg_name: p.vals for p in step.args} for step in mock_steps]
    assert config_params == passed_params


def test_malfored_return_experiment(mock_steps, tmp_path):
    bad_steps = [
        mock_steps[0],
        ExpStep(
            mock_steps[1].name,
            mock_part2.bad_runnable,  # type: ignore
            "mitosis.tests.mock_part2:bad_runnable",
            mock_steps[1].lookup,
            mock_steps[1].lookup_ref,
            mock_steps[1].group,
            mock_steps[1].args,
            mock_steps[1].untracked_args,
        ),
    ]
    with pytest.raises(nbclient.exceptions.CellExecutionError):
        mitosis.run(
            bad_steps,
            debug=True,
            trials_folder=tmp_path,
        )


def test_load_toml():
    parent = Path(__file__).resolve().parent
    tomlfile = parent / "test_pyproject.toml"
    result = _disk.load_mitosis_steps(tomlfile)["nothing"]
    expected = (
        "mitosis.tests.mock_part1:do_nothing",
        "mitosis.tests.mock_paper:lookup_default",
    )
    assert result == expected


def test_load_bad_toml():
    parent = Path(__file__).resolve().parent
    tomlfile = parent / "pyproject_missing.toml"
    with pytest.raises(RuntimeError, match="does not have a tool"):
        _disk.load_mitosis_steps(tomlfile)
    tomlfile = parent / "pyproject_malformed.toml"
    with pytest.raises(RuntimeError, match="table is malformed"):
        _disk.load_mitosis_steps(tomlfile)


def test_unpack():
    from importlib.metadata import version

    obj_ref = "importlib.metadata:version"
    result = unpack(obj_ref)
    assert result is version
