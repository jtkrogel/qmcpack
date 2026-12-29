import pytest

from ..developer import obj
from ..observables import AttributeProperties, DefinedAttributeBase
from ..testing import check_object_eq
from . import NexusTestOrder

pytestmark = pytest.mark.order(NexusTestOrder.OBSERVABLES)

def test_defined_attribute_base():
    # empty init
    p = AttributeProperties()
    o = DefinedAttributeBase()

    pref = obj(
        assigned        = set(),
        deepcopy        = False,
        default         = None,
        dest            = None,
        name            = None,
        no_default      = False,
        required        = False,
        type            = None,
        )
    assert(check_object_eq(p,pref))
    assert(len(o)==0)

    # init
    p = AttributeProperties(
        default  = 2,
        dest     = 'nest',
        deepcopy = True,
        )

    pref = obj(
        assigned        = {'dest', 'default', 'deepcopy'},
        deepcopy        = True,
        default         = 2,
        dest            = 'nest',
        name            = None,
        no_default      = False,
        required        = False,
        type            = None,
        )
    assert(check_object_eq(p,pref))


    # define attributes
    class DA(DefinedAttributeBase):
        pass
    #end class DA

    da_attributes = obj(
        a = obj(
            default    = 1,
            ),
        b = obj(
            default    = 2,
            type       = int,
            required   = True,
            ),
        c = obj(
            dest       = 'nest',
            type       = str,
            ),
        d = obj(
            type       = dict,
            deepcopy   = True,
            no_default = True,
            ),
        nest = obj(
            type       = obj,
            default    = obj,
            ),
        )

    DA.define_attributes(**da_attributes)

    def get_class_dict(cls):
        o = obj(**cls.__dict__)
        for k in list(o.keys()):
            if k.startswith('_'):
                del o[k]
            #end if
        #end for
        return o
    #end def get_class_dict

    o = get_class_dict(DA)

    oref = obj(
        deepcopy_attributes = {'d'},
        required_attributes = {'b'},
        sublevel_attributes = {'c'},
        toplevel_attributes = {'d', 'a', 'b', 'nest'},
        typed_attributes    = {'d', 'c', 'b', 'nest'},
        attribute_definitions = obj(
            a = obj(
                assigned        = {'default'},
                deepcopy        = False,
                default         = 1,
                dest            = None,
                name            = 'a',
                no_default      = False,
                required        = False,
                type            = None,
                ),
            b = obj(
                assigned        = {'required', 'default', 'type'},
                deepcopy        = False,
                default         = 2,
                dest            = None,
                name            = 'b',
                no_default      = False,
                required        = True,
                type            = int,
                ),
            c = obj(
                assigned        = {'dest', 'type'},
                deepcopy        = False,
                default         = None,
                dest            = 'nest',
                name            = 'c',
                no_default      = False,
                required        = False,
                type            = str,
                ),
            d = obj(
                assigned        = {'deepcopy', 'no_default', 'type'},
                deepcopy        = True,
                default         = None,
                dest            = None,
                name            = 'd',
                no_default      = True,
                required        = False,
                type            = dict,
                ),
            nest = obj(
                assigned        = {'default', 'type'},
                deepcopy        = False,
                default         = obj,
                no_default      = False,
                dest            = None,
                name            = 'nest',
                required        = False,
                type            = obj,
                ),
            ),
        )

    assert(check_object_eq(o,oref))


    class DA2(DA):
        pass
    #end class DA2

    DA2.define_attributes(
        DA,
        e = obj(
            required = True,
            )
        )

    o = get_class_dict(DA)
    assert(check_object_eq(o,oref))

    o2 = get_class_dict(DA2)
    oref.required_attributes.add('e')
    oref.toplevel_attributes.add('e')
    oref.attribute_definitions.e = obj(
        assigned        = {'required'},
        deepcopy        = False,
        default         = None,
        dest            = None,
        name            = 'e',
        no_default      = False,
        required        = True,
        type            = None,
        )
    assert(check_object_eq(o2,oref))


    # empty init
    da = DA()
    assert(len(da)==0)
    assert(not da.check_attributes())


    # set_default_attributes
    da.set_default_attributes()

    da_ref = obj(
        a    = 1,
        b    = 2,
        nest = obj(
            c = None,
            ),
        )

    assert(check_object_eq(da,da_ref))
    assert(not da.check_attributes())


    # set_attributes/init
    da = DA(
        a = 2,
        b = 3,
        c = 'hi',
        d = dict(a=2),
        )

    da_ref = obj(
        a = 2,
        b = 3,
        d = {'a': 2},
        nest = obj(
            c = 'hi',
            ),
        )

    assert(check_object_eq(da,da_ref))
    assert(da.check_attributes())


    # set_attribute
    da = DA()

    assert('b' not in da)
    da.set_attribute('b',5)
    assert('b' in da)
    assert(da.b==5)

    with pytest.raises(
        ValueError,
        match='Cannot set unrecognized attribute "unknown"',
        ):
        da.set_attribute('unknown',None)

    da.set_attribute('b',3)
    assert(da.b==3)

    with pytest.raises(
        TypeError,
        match='Cannot set attribute "b"',
        ):
        da.set_attribute('b',3.5)


    # get_attribute
    da = DA()

    da.set_attribute('b',5)
    assert('b' in da)
    assert(da.b==5)

    assert(da.get_attribute('b')==5)
    assert(da.get_attribute('a',None) is None)
    assert(da.get_attribute('c',None) is None)

    with pytest.raises(
        ValueError,
        match='Cannot get unrecognized attribute "unknown"',
        ):
        da.get_attribute('unknown')

    with pytest.raises(
        ValueError,
        match='Cannot get attribute "a"',
        ):
        da.get_attribute('a')

    with pytest.raises(
        ValueError,
        match='Cannot get attribute "c" at location "nest"',
        ):
        da.get_attribute('c')


    # default values
    class DA_def(DefinedAttributeBase):
        pass
    #end class DA_def
    DA_def.set_unassigned_default(None)

    class DA_def2(DA_def):
        pass
    #end class DA_def2

    DA_def2.define_attributes(**da_attributes)

    assert(not hasattr(DefinedAttributeBase,'unassigned_default'))
    assert(hasattr(DA_def ,'unassigned_default'))
    assert(hasattr(DA_def2,'unassigned_default'))
    assert(DA_def.unassigned_default is None)
    assert(DA_def2.unassigned_default is None)

    da = DA_def2()
    assert('a' not in da)
    assert('c' not in da)
    assert('nest' not in da)
    assert(da.get_attribute('a',None) is None)
    assert(da.get_attribute('c',None) is None)

    with pytest.raises(
        ValueError,
        match='Cannot get attribute "a"',
        ):
        da.get_attribute('a')

    with pytest.raises(
        ValueError,
        match='Cannot get attribute "c" at location "nest"',
        ):
        da.get_attribute('c')

    da.set_default_attributes()

    da_ref = obj(
        a = 1,
        b = 2,
        nest = obj(
            c = None,
            )
        )

    assert(check_object_eq(da,da_ref))

    da.b = None

    assert(da.get_attribute('a')==1)
    assert(da.get_attribute('b',assigned=False) is None)
    assert(da.get_attribute('c',assigned=False) is None)
    assert(da.get_attribute('a',2)==1)
    assert(da.get_attribute('a',assigned=False)==1)

    with pytest.raises(
        ValueError,
        match='Cannot get attribute "b"',
        ):
        da.get_attribute('b')

    with pytest.raises(
        ValueError,
        match='Cannot get attribute "c" at location "nest',
        ):
        da.get_attribute('c')

#end def test_defined_attribute_base


@pytest.mark.parametrize('type_layout',['scalar','fixed_array','variable_array'])
def test_momentum_named_species_and_legacy_reader(tmp_path,type_layout):
    import h5py
    import numpy as np
    from ..observables import MomentumDistributionQMC, StatFile

    path = tmp_path/'momentum.h5'
    kpoints = np.array([[0.,0.,0.],[1.,0.,0.]])
    up = np.array([[1.,0.],[2.,1.],[3.,2.],[4.,3.]])
    down = up/2
    with h5py.File(path,'w') as f:
        for name in ('custom','another'):
            g = f.create_group(name)
            if type_layout=='variable_array':
                metadata = g.create_group('output_metadata')
                metadata['type'] = np.array(['MomentumDistribution'], dtype=h5py.string_dtype())
                metadata['name'] = name
                metadata['schema_version'] = 0
                metadata['representation'] = 'reciprocal_vector'
                metadata['kpoints'] = kpoints
                metadata['species/0/name'] = 'u'
                metadata['species/1/name'] = 'd'
            elif type_layout=='scalar':
                g['type'] = 'MomentumDistribution'
            elif type_layout=='fixed_array':
                # Actual C++ hdf_archive string output is a length-one array.
                g['type'] = np.array([b'MomentumDistribution'])
            #end if
            if type_layout != 'variable_array':
                g['kpoints'] = kpoints
                g['value'] = up+down
                g['species_names'] = np.array(['u','d'],dtype='S')
            g['species/0/value'] = up
            g['species/1/value'] = down
        #end for
    #end with
    momentum = MomentumDistributionQMC()
    with pytest.raises(ValueError,match='multiple'):
        momentum.read_stat_h5(str(path))
    #end with
    momentum.read_stat_h5(str(path),name='custom',equil=1)
    raw = momentum.get_raw_data()
    np.testing.assert_allclose(raw.tot.nk,(up+down)[1:].mean(axis=0))
    np.testing.assert_allclose(raw.u.nk,up[1:].mean(axis=0))
    np.testing.assert_allclose(raw.d.nk,down[1:].mean(axis=0))
    np.testing.assert_allclose(raw.pol.nk,(up-down)[1:].mean(axis=0))
    # Perfectly correlated blocks: error of (u-d) equals error(u)/2.
    np.testing.assert_allclose(raw.pol.nk_err,raw.u.nk_err/2)
    with pytest.raises(ValueError,match='was not found'):
        momentum.read_stat_h5(str(path),name='missing')
    #end with
    legacy = tmp_path/'legacy_momentum.h5'
    with h5py.File(legacy,'w') as f:
        f['nofk/kpoints'] = kpoints
        f['nofk/value'] = up
    #end with
    momentum.read_stat_h5(str(legacy))
    assert set(momentum.get_raw_data().keys())=={'tot'}
    np.testing.assert_allclose(momentum.get_raw_data().tot.nk,up.mean(axis=0))
#end def test_momentum_named_species_and_legacy_reader
