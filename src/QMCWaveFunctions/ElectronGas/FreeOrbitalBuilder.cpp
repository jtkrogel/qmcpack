#include "OhmmsData/AttributeSet.h"
#include "LongRange/StructFact.h"
#include "LongRange/KContainer.h"
#include "QMCWaveFunctions/ElectronGas/FreeOrbital.h"
#include "QMCWaveFunctions/ElectronGas/FreeOrbitalBuilder.h"

namespace qmcplusplus
{
FreeOrbitalBuilder::FreeOrbitalBuilder(ParticleSet& els, Communicate& comm, xmlNodePtr cur)
    : SPOSetBuilder("PW", comm), targetPtcl(els)
{}

std::unique_ptr<SPOSet> FreeOrbitalBuilder::createSPOSetFromXML(xmlNodePtr cur)
{
  int norb = -1;
  std::string spo_object_name;
  PosType twist(0.0);
  OhmmsAttributeSet attrib;
  attrib.add(norb, "size");
  attrib.add(twist, "twist");
  attrib.add(spo_object_name, "name");
  attrib.put(cur);

  if (norb <= 0)
    throw std::runtime_error("free orbital SPO set requires a positive size");

  auto lattice = targetPtcl.getLattice();

  PosType tvec = lattice.k_cart(twist);
#ifdef QMC_COMPLEX
  const int npw = norb;
  targetPtcl.setTwist(twist);
  app_log() << "twist fraction = " << twist << std::endl;
  app_log() << "twist cartesian = " << tvec << std::endl;
#else
  const int npw = std::ceil((norb + 1.0) / 2);
  if (2 * npw - 1 != norb)
  {
    std::ostringstream msg;
    msg << "norb = " << norb << " npw = " << npw;
    msg << " cannot be ran in real PWs (sin, cos)" << std::endl;
    msg << "either use complex build or change the size of SPO set" << std::endl;
    msg << "ideally, set size to a closed shell of PWs." << std::endl;
    throw std::runtime_error(msg.str());
  }
  for (int ldim = 0; ldim < twist.size(); ldim++)
  {
    if (std::abs(twist[ldim]) > 1e-16)
      throw std::runtime_error("no twist for real orbitals");
  }
#endif

  // extract npw k-points from container
  // kpts_cart is sorted by magnitude
  std::vector<PosType> kpts(npw);
  KContainer klists;
  RealType kcut = lattice.LR_kc; // to-do: reduce kcut to >~ kf
  klists.updateKLists(lattice, kcut, lattice.ndim, twist);

  // k0 is not in kpts_cart
  kpts[0] = tvec;
#ifdef QMC_COMPLEX
  if (static_cast<std::size_t>(npw - 1) > klists.getKptsCart().size())
    throw std::runtime_error("FreeOrbital: reciprocal cutoff contains too few plane waves for requested size");
  for (int ik = 1; ik < npw; ik++)
  {
    kpts[ik] = klists.getKptsCart()[ik - 1];
  }
#else
  const int nktot = klists.getKpts().size();
  std::vector<int> mkidx(npw, 0);
  int ik = 1;
  for (int jk = 0; jk < nktot && ik < npw; jk++)
  {
    // check if -k is already chosen
    const int jmk = klists.getMinusK(jk);
    if (in_list(jk, mkidx))
      continue;
    // if not, then add this kpoint
    kpts[ik]  = klists.getKptsCart()[jk];
    mkidx[ik] = jmk; // keep track of its minus
    ik++;
    if (ik >= npw)
      break;
  }
#endif
#ifndef QMC_COMPLEX
  if (ik < npw)
    throw std::runtime_error("FreeOrbital: reciprocal cutoff contains too few real plane-wave pairs for requested size");
#endif
  auto sposet = std::make_unique<FreeOrbital>(spo_object_name, kpts);
  orbital_provenance::Cell cell;
  orbital_provenance::Position reduced_twist;
  bool fully_periodic = true;
  for (int d = 0; d < 3; ++d)
  {
    reduced_twist[d] = twist[d];
    fully_periodic = fully_periodic && lattice.BoxBConds[d];
    for (int j = 0; j < 3; ++j) cell[3*d+j] = lattice.R(d,j);
  }
  std::vector<orbital_provenance::Position> vectors(kpts.size());
  for (std::size_t i = 0; i < kpts.size(); ++i)
    for (int d = 0; d < 3; ++d) vectors[i][d] = kpts[i][d];
#ifdef QMC_COMPLEX
  constexpr bool complex_orbitals = true;
#else
  constexpr bool complex_orbitals = false;
#endif
  sposet->setOrbitalProvenance(makePlaneWaveProvenance(spo_object_name, vectors, cell, reduced_twist,
                                                     complex_orbitals, fully_periodic,
                                                     8 * std::numeric_limits<RealType>::epsilon()));
  sposet->report("  ");
  return sposet;
}

bool FreeOrbitalBuilder::in_list(const int j, const std::vector<int> l)
{
  for (int i = 0; i < l.size(); i++)
  {
    if (j == l[i])
      return true;
  }
  return false;
}

} // namespace qmcplusplus
