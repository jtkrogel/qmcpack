"""Keep absence distinct from explicit false for native spinor preflight."""
import pytest
from ..qmcpack_input import (
    spindensity, gofr, paircorrelation, energydensity, onebodydensitymatrices,
    momentumdistribution, structurefactor,
)

@pytest.mark.parametrize('estimator', [spindensity, gofr, paircorrelation, energydensity,
                                      momentumdistribution,
                                      structurefactor])
@pytest.mark.parametrize('selection', [None, True, False])
def test_spin_selection_provenance(estimator, selection):
    options = dict(name='physical_observable')
    if selection is not None:
        options['spin_resolved'] = selection
    xml = estimator(**options).write()
    assert ('spin_resolved=' in xml) == (selection is not None)
    if selection is not None:
        assert 'spin_resolved="{}"'.format('yes' if selection else 'no') in xml

@pytest.mark.parametrize('estimator', [spindensity, gofr, paircorrelation, energydensity,
                                      momentumdistribution,
                                      structurefactor])
@pytest.mark.parametrize('selection', ['yes', 'no'])
def test_spin_parameter_canonicalization(estimator, selection):
    from ..xmlreader import XMLreader
    xml = "<estimator name='observable'><parameter name='spin_resolved'>"+selection+"</parameter></estimator>"
    tree = XMLreader('', xml=xml).obj
    tree.condense()
    output = estimator(tree.estimator).write()
    assert 'spin_resolved="'+selection+'"' in output
    assert 'name="spin_resolved"' not in output

@pytest.mark.parametrize('selection', [None, True, False])
def test_rdm_spin_summed_round_trip(selection):
    from ..xmlreader import XMLreader
    options = dict(name='rdm', basis=['up', 'down'])
    if selection is not None:
        options['spin_summed'] = selection
    output = onebodydensitymatrices(**options).write()
    assert ('spin_summed=' in output) == (selection is not None)
    assert 'spin_resolved' not in output
    tree = XMLreader('', xml=output).obj
    tree.condense()
    assert onebodydensitymatrices(tree.estimator).write() == output

@pytest.mark.parametrize('selection', ['yes', 'no'])
def test_rdm_spin_summed_parameter_form(selection):
    from ..xmlreader import XMLreader
    text = "<estimator name='rdm'><parameter name='basis'>a b</parameter><parameter name='spin_summed'>"+selection+"</parameter></estimator>"
    tree = XMLreader('', xml=text).obj
    tree.condense()
    output = onebodydensitymatrices(tree.estimator).write()
    assert 'spin_summed="'+selection+'"' in output
    assert 'name="spin_summed"' not in output

@pytest.mark.parametrize('selection', [True, 'yes'])
def test_rdm_spin_sum_requires_shared_basis(selection):
    from ..qmcpack_input import density_matrix_basis
    estimator = onebodydensitymatrices(name='rdm', spin_summed=selection,
        species_bases=[density_matrix_basis(species='u', sposets='a'),
                       density_matrix_basis(species='d', sposets='a')])
    with pytest.raises(ValueError, match='explicitly shared'):
        estimator.write()

@pytest.mark.parametrize('mode', ['source','numerical'])
@pytest.mark.parametrize('check', [False,True])
def test_rdm_normalization_controls_round_trip(mode,check):
    from ..xmlreader import XMLreader
    options=dict(name='rdm',basis=['a','b'],normalization=mode,check_normalization=check,
                 normalization_tolerance=1e-4,normalization_points=16)
    output=onebodydensitymatrices(**options).write()
    tree=XMLreader('',xml=output).obj
    tree.condense()
    assert onebodydensitymatrices(tree.estimator).write()==output
    assert 'name="normalization"' in output
    assert 'name="check_normalization"' in output
