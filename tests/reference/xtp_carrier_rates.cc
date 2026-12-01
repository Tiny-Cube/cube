// Independent reference driver. Link against VOTCA-XTP, not Cube.
#include <votca/tools/constants.h>
#include <votca/xtp/rate_engine.h>
#include <iomanip>
#include <iostream>

int main() {
  using namespace votca::xtp;
  const double au = votca::tools::conv::ev2hrt;
  Rate_Engine engine(300.0 * votca::tools::conv::kB * au, Eigen::Vector3d::Zero());
  Segment a("A", 0), b("B", 1);
  QMPair pair(0, &a, &b, Eigen::Vector3d(1, 0, 0));
  const QMStateType e = QMStateType::Electron;
  // Supply the four deformation costs so that getReorg12 and getReorg21
  // evaluate Eq. 9.12 on the respective final-state energy surfaces.
  a.setU_nX_nN(.08 * au, e);
  a.setU_xN_xX(.22 * au, e);
  b.setU_nX_nN(.13 * au, e);
  b.setU_xN_xX(.17 * au, e);
  a.setEMpoles(e, 0.);
  b.setEMpoles(e, .05 * au);
  pair.setJeff2((.010 * au) * (.010 * au), e);
  auto rates = engine.Rate(pair, e);
  std::cout << std::setprecision(17) << pair.getReorg12(e) / au << " "
            << pair.getReorg21(e) / au << " " << rates.rate12 << " " << rates.rate21 << "\n";
}
