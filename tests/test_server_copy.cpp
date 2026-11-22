// בדיקת העתקה/הזזה של Server באמצע ריצה (לא להגשה).
// usage: test_server_copy <config> <mode> <k>
//   ref       : serve רגיל
//   copy      : k צעדים, Server c(s), מוחקים את s, c.serve()
//   copyBoth  : k צעדים, Server c(s), ממשיכים את s עד הסוף ואז את c עד הסוף
//   assign    : k צעדים, Server t(config); t.step(); t = s; מוחקים את s, t.serve()
//   move      : k צעדים, Server m(std::move(s)); m.serve(); s.serve()
//   moveAssign: k צעדים, Server t(config); t = std::move(s); t.serve(); s.serve()
//   self      : k צעדים, s = s; s.serve()
#include "Server.h"
#include <iostream>
#include <string>
#include <utility>
#include <cstdlib>

int main(int argc, char** argv) {
    std::string cfg = argv[1], mode = argv[2];
    int k = std::atoi(argv[3]);
    Server* s = new Server(cfg);
    for (int i = 0; i < k; i++) s->step();
    if (mode == "ref") { s->serve(); delete s; }
    else if (mode == "copy") { Server* c = new Server(*s); delete s; c->serve(); delete c; }
    else if (mode == "copyBoth") { Server c(*s); s->serve(); std::cout << "---" << std::endl; c.serve(); delete s; }
    else if (mode == "assign") { Server t(cfg); t.step(); t = *s; delete s; t.serve(); }
    else if (mode == "move") { Server m(std::move(*s)); m.serve(); std::cout << "--- moved-from:" << std::endl; s->serve(); delete s; }
    else if (mode == "moveAssign") { Server t(cfg); t.step(); t = std::move(*s); t.serve(); std::cout << "--- moved-from:" << std::endl; s->serve(); delete s; }
    else if (mode == "self") { Server& r = *s; *s = r; s->serve(); delete s; }
    return 0;
}
