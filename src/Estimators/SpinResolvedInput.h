// Collinear selection and explicit-input provenance shared by five estimators.
#ifndef QMCPLUSPLUS_SPINRESOLVEDINPUT_H
#define QMCPLUSPLUS_SPINRESOLVEDINPUT_H
#include "InputSection.h"
namespace qmcplusplus
{
class SpinResolvedInput
{
public:
  bool get_spin_resolved() const { return spin_resolved_; }
  bool has_spin_resolved() const { return explicit_spin_resolved_; }
  bool is_automatic_spinor() const { return automatic_spinor_; }
  std::string get_spin_treatment() const
  { return automatic_spinor_ ? "automatic_spinor" : (spin_resolved_ ? "collinear_resolved" : "collinear_unresolved"); }
  void resolveSpin(bool spinor, const std::string& type)
  {
    if (spinor && explicit_spin_resolved_)
      throw UniformCommunicateError(type + ": spinor wavefunctions require omission of spin_resolved (both yes and no are invalid)");
    automatic_spinor_ = spinor;
    if (!explicit_spin_resolved_) spin_resolved_ = !spinor;
  }
protected:
  void readSpinResolved(InputSection& input)
  {
    explicit_spin_resolved_ = input.setIfInInput(spin_resolved_, "spin_resolved");
  }
private:
  bool automatic_spinor_ = false;
  bool spin_resolved_ = true;
  bool explicit_spin_resolved_ = false;
};
}
#endif
