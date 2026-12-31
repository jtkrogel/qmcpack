//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2020 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: SpinDensity.cpp
//////////////////////////////////////////////////////////////////////////////////////
#include "SpinDensityInput.h"

namespace qmcplusplus
{
SpinDensityInput::SpinDensityInput(xmlNodePtr cur)
{
  input_section_.readXML(cur);
  input_section_.setIfInInput(name_, "name");
  input_section_.setIfInInput(write_report_, "report");
  input_section_.setIfInInput(save_memory_, "save_memory");
}
} // namespace qmcplusplus
