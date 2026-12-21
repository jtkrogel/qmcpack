"""Keep absence distinct from explicit false for native spinor preflight."""
import pytest
from ..qmcpack_input import (
    spindensity, gofr, paircorrelation, energydensity, onebodydensitymatrices,
    momentumdistribution, structurefactor,
)

@pytest.mark.parametrize('estimator', [spindensity, gofr, paircorrelation, energydensity,
                                      onebodydensitymatrices, momentumdistribution,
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
                                      onebodydensitymatrices, momentumdistribution,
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
