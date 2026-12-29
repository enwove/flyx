// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The dashboard's routes that manage this machine's server, a file a subject.  Each route's access check stands where
// the route is added, ahead of its handler; GET /v1/load also asks for the API key, and has both checks in its handler
// (manage.cpp).
#pragma once

#include "apps/flyx-server/server.h"

namespace flyx::server {

using RouteHandler = void (*)(Server& s, const httplib::Request& q, httplib::Response& r);

// `handle` behind require_access: whom the route answers, and what a refusal says it does.
httplib::Server::Handler gated(Server* s, Access level, const char* what, RouteHandler handle);

void add_library_routes(httplib::Server& http, Server* s);  // library_routes.cpp: the models a load can name
void add_hub_routes(httplib::Server& http, Server* s);      // hub_routes.cpp: what the Hub offers
void add_desktop_routes(httplib::Server& http, Server* s);  // desktop_routes.cpp: this machine's desktop

// The Hub's failure as this server's answer.
void hub_error(httplib::Response& res, const hub::HubOutcome& out, const std::string& err);

}  // namespace flyx::server
