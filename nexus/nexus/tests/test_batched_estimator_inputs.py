"""Native batched estimator schemas, generation and XML round trips."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from ..qmcpack_input import (
    gofr, paircorrelation, spindensity,
    QIobj, onebodydensitymatrices, density_matrix_basis, momentumdistribution,
    structurefactor, energydensity, magnetizationdensity, generate_estimators_batched,
    momentum, wavefunction, bspline_builder, sposet, make_collection,
)
from ..xmlreader import XMLreader


def parse(cls, text):
    tree = XMLreader('', xml=text).obj
    tree.condense()
    return cls(tree.estimator)


def native_cases():
    return dict(
        structure=structurefactor(type='StructureFactor',name='sf',target='e',writerho=True,
                                  kpoints=np.array([[3,-1,0],[0,0,0],[2,1,-2]],dtype=int)),
        energy_top=energydensity(type='EnergyDensity',name='ed',grid=[4,3,2],cell=np.eye(3),corner=[0,0,0]),
        magnetization=magnetizationdensity(type='MagnetizationDensity',name='mag',grid=[2,2,2],cell=np.eye(3),
                                          corner=[0,0,0],integrator='montecarlo',samples=8),
        momentum=momentumdistribution(type='MomentumDistribution',name='nk',samples=8,kmax=2.5),
        rdm_shared=onebodydensitymatrices(type='OneBodyDensityMatrices',name='shared',basis=['spo_up','spo_virtual'],
                                        integrator='density',samples=65,warmup=0,use_drift=True),
        rdm_species=onebodydensitymatrices(type='OneBodyDensityMatrices',name='separate',species_bases=[
            density_matrix_basis(species='u',sposets=['spo_up','spo_virtual']),
            density_matrix_basis(species='d',sposets='spo_down')],integrator='uniform_grid',points=8,
                                          normalization_points=16),
    )


def test_native_batched_roundtrip(monkeypatch):
    monkeypatch.setattr(QIobj,'permissive_write',False)
    monkeypatch.setattr(QIobj,'permissive_read',False)
    for est in native_cases().values():
        text = est.write(first=True)
        again = parse(type(est),text)
        assert again.write(first=True)==text
        assert ET.fromstring(text).get('name')==est.name
    sf = native_cases()['structure']
    root = ET.fromstring(sf.write())
    points = root.find("parameter[@name='kpoints']").text.split()
    assert [int(v) for v in points]==[3,-1,0,0,0,0,2,1,-2]


@pytest.mark.parametrize('count',[1,2])
def test_density_basis_children_do_not_collide_with_shared_parameter(count):
    body = "<basis species='u' sposets='a b'/>"+("<basis species='d' sposets='c'/>" if count==2 else '')
    est = parse(onebodydensitymatrices,"<estimator type='OneBodyDensityMatrices' name='rdm'>"+body+"</estimator>")
    assert 'basis' not in est
    assert len(est.species_bases)==count
    assert len(ET.fromstring(est.write()).findall('basis'))==count
    for shared in ["<parameter name='basis'>a b</parameter>","<basis>a b</basis>"]:
        est = parse(onebodydensitymatrices,"<estimator type='OneBodyDensityMatrices' name='rdm'>"+shared+"</estimator>")
        assert 'species_bases' not in est
        assert len(ET.fromstring(est.write()).findall('basis'))==0
        assert ET.fromstring(est.write()).find("parameter[@name='basis']") is not None


def test_density_basis_conflicts_are_errors():
    for body in ["<basis species='u' sposets='a'/><basis species='u' sposets='b'/>",
                 "<parameter name='basis'>shared</parameter><basis species='u' sposets='a'/>",
                 "<basis species='u'/>"]:
        with pytest.raises(ValueError):
            parse(onebodydensitymatrices,"<estimator type='OneBodyDensityMatrices' name='rdm'>"+body+"</estimator>")


def test_attribute_parameter_forms_are_canonical():
    est = parse(momentumdistribution,"<estimator type='MomentumDistribution' name='nk'>"
                "<parameter name='samples'>8</parameter><parameter name='kmax'>2.5</parameter>"
                "</estimator>")
    root = ET.fromstring(est.write())
    assert root.get('samples')=='8'
    assert not root.findall('parameter')
    est = parse(onebodydensitymatrices,"<estimator type='OneBodyDensityMatrices' basis='a b' samples='8'/>")
    root = ET.fromstring(est.write())
    assert root.find("parameter[@name='basis']").text.split()==['a','b']
    assert root.find("parameter[@name='samples']").text.strip()=='8'
    assert 'basis' not in root.attrib and 'samples' not in root.attrib
    est = parse(structurefactor,"<estimator type='StructureFactor' name='sf'>"
                "<parameter name='kmax'>2.5</parameter></estimator>")
    root = ET.fromstring(est.write())
    assert root.find("parameter[@name='kmax']") is not None
    with pytest.raises(ValueError,match='Duplicate'):
        parse(momentumdistribution,"<estimator type='MomentumDistribution' samples='4'>"
              "<parameter name='samples'>8</parameter></estimator>")


def test_batched_generator_preserves_names_species_and_distinct_instances():
    cases = native_cases()
    estimators = generate_estimators_batched([cases['rdm_shared'],cases['rdm_species'],cases['momentum']])
    assert set(estimators.keys())=={'shared','separate','nk'}
    assert list(estimators.shared.basis)==['spo_up','spo_virtual']
    assert len(estimators.separate.species_bases)==2
    for est in estimators:
        assert 'energy_matrix' not in est.write()
        assert 'reuse=' not in est.write()
    assert 'energy_matrix' not in onebodydensitymatrices.defaults
    converted = generate_estimators_batched([momentum(name='old',hdf5=True,wavefunction='psi0',samples=5,kmax=2.5)])
    assert converted.old.type=='MomentumDistribution'
    assert 'hdf5' not in converted.old
    assert 'wavefunction' not in converted.old


def test_batched_generator_retains_spo_object_construction():
    wf = wavefunction(name='psi0',target='e')
    wf.sposet_builders = make_collection([
        bspline_builder(type='bspline',href='orbitals.h5',sposets=[sposet(name='occupied',size=2)])])
    est = onebodydensitymatrices(name='rdm',basis=sposet(name='virtual',type='bspline',size=3))
    generated = generate_estimators_batched([est],wf_elem=wf)
    assert generated.rdm.basis==['virtual']
    assert 'virtual' in wf.sposet_builders.bspline.sposets
    assert 'energy_matrix' not in generated.rdm


def test_native_estimator_defaults_emit_supported_types():
    for est,expected in [(structurefactor(kmax=2.5),'StructureFactor'),
                         (energydensity(grid=[2,2,2]),'EnergyDensity')]:
        est.incorporate_defaults()
        root = ET.fromstring(est.write())
        assert root.get('type')==expected
        assert root.get('name')==expected



def test_rotated_gaussian_1rdm_basis_round_trip():
    from ..qmcpack_input import molecular_orbital_builder

    xml = (
        "<sposet_builder type='MolecularOrbital' name='helium' source='ion0' "
        "transform='no' gpu='no' PBCimages='4 4 4' twist='0.1 0 0' href='orbitals.h5'>"
        "<basisset name='LCAOBSet' keyword='GTO' transform='no'/>"
        "<rotated_sposet name='selected'>"
        "<sposet name='reference' size='2'><coefficient size='5' spindataset='0'/></sposet>"
        "<opt_vars>0.37 0.13</opt_vars>"
        "</rotated_sposet></sposet_builder>"
    )
    tree = XMLreader('', xml=xml).obj
    tree.condense()
    result = ET.fromstring(molecular_orbital_builder(tree.sposet_builder).write())
    assert result.get('gpu') == 'no'
    assert [int(x) for x in result.get('PBCimages').split()] == [4, 4, 4]
    assert [float(x) for x in result.get('twist').split()] == [0.1, 0.0, 0.0]
    assert result.find('basisset').get('keyword') == 'GTO'
    rotation = result.find('rotated_sposet')
    assert rotation.get('name') == 'selected'
    assert [float(x) for x in rotation.find('opt_vars').text.split()] == [0.37, 0.13]

    estimator = parse(onebodydensitymatrices, "<estimator type='OneBodyDensityMatrices' name='rdm'>"
                      "<parameter name='basis'>selected</parameter></estimator>")
    output = ET.fromstring(estimator.write())
    assert output.find("parameter[@name='basis']").text.split() == ['selected']


def test_named_bspline_builders_preserve_1rdm_trial_and_measurement_bases():
    xml = """
    <wavefunction name="psi0" target="e">
      <sposet_builder type="bspline" name="trial_builder" href="trial.h5">
        <sposet name="trial" size="1"/>
      </sposet_builder>
      <sposet_builder type="bspline" name="measurement_builder" href="measurement.h5">
        <sposet name="measurement" size="7"/>
        <sposet name="measurement_down" size="3"/>
      </sposet_builder>
    </wavefunction>
    """
    tree = XMLreader('', xml=xml).obj
    tree.condense()
    wf = wavefunction(tree.wavefunction)
    builders = ET.fromstring(wf.write()).findall('sposet_builder')
    assert [b.get('name') for b in builders] == ['trial_builder', 'measurement_builder']
    assert [b.get('href') for b in builders] == ['trial.h5', 'measurement.h5']
    assert [[s.get('name') for s in b.findall('sposet')] for b in builders] == [
        ['trial'], ['measurement', 'measurement_down'],
    ]
    assert wf.sposet_builders.bspline.href == 'trial.h5'

@pytest.mark.parametrize('estimator', [gofr, spindensity, paircorrelation, energydensity,
                                      momentumdistribution, structurefactor])
def test_estimators_reject_removed_spin_resolution(estimator):
    with pytest.raises(ValueError, match='spin_resolved'):
        estimator(name='physical_observable', spin_resolved=True)


@pytest.mark.parametrize('selection', ['yes', 'no'])
def test_density_matrix_species_sum_round_trip(selection):
    estimator = parse(onebodydensitymatrices, "<estimator type='OneBodyDensityMatrices'>"
                      "<parameter name='basis'>a b</parameter>"
                      f"<parameter name='species_summed'>{selection}</parameter></estimator>")
    assert ET.fromstring(estimator.write()).get('species_summed') == selection
    assert parse(onebodydensitymatrices, estimator.write()).write() == estimator.write()
    separate = [density_matrix_basis(species='u', sposets='a'), density_matrix_basis(species='d', sposets='b')]
    if selection == 'yes':
        with pytest.raises(ValueError, match='explicitly shared'):
            onebodydensitymatrices(species_summed=True, species_bases=separate).write()
    else:
        assert ET.fromstring(onebodydensitymatrices(species_summed=False, species_bases=separate).write()).get(
            'species_summed') == 'no'


@pytest.mark.parametrize('mode,check', [('source', False), ('numerical', True)])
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



def test_kpoint_resolved_xml_round_trip(tmp_path):
    import xml.etree.ElementTree as ET
    from ..qmcpack_input import QmcpackInput
    path = tmp_path / 'kpoint.xml'
    path.write_text("<simulation><qmcsystem><estimators>"
                    "<estimator type='OneBodyDensityMatrices' name='rdm'>"
                    "<parameter name='basis'>selected</parameter>"
                    "<parameter name='kpoint_resolved'>yes</parameter>"
                    "</estimator></estimators></qmcsystem></simulation>")
    estimator = ET.fromstring(QmcpackInput(path).write()).find('qmcsystem/estimators/estimator')
    assert estimator.get('kpoint_resolved') == 'yes'



def test_input_round_trip_keeps_repeated_public_types(tmp_path):
    import xml.etree.ElementTree as ET
    from ..qmcpack_input import QmcpackInput
    root = ET.Element('simulation')
    estimators = ET.SubElement(ET.SubElement(root, 'qmcsystem'), 'estimators')
    kinds = ['SpinDensity', 'MagnetizationDensity', 'StructureFactor',
             'MomentumDistribution', 'OneBodyDensityMatrices', 'PairCorrelation',
             'EnergyDensity', 'SelfHealingOverlap']
    for kind in kinds:
        for suffix in ('first', 'second'):
            ET.SubElement(estimators, 'estimator', type=kind, name=kind + suffix)
    path = tmp_path / 'input.xml'
    ET.ElementTree(root).write(path)
    parsed = QmcpackInput(path)
    written = ET.fromstring(parsed.write())
    actual = written.findall('qmcsystem/estimators/estimator')
    assert len(actual) == 16
    assert {(e.get('type'), e.get('name')) for e in actual} == {
        (kind, kind + suffix) for kind in kinds for suffix in ('first', 'second')}
