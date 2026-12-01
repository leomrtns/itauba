/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file itauba.h
    \brief Optional umbrella; include one task header instead for a narrow interface.
    signal.h corrects rows; analysis.h summarises/selects; unmix.h fits factors;
    kalman.h models ordered rows; bayes.h samples posteriors; uncertainty.h
    propagates supplied draws. All include their core types automatically.
    This header declares everything but executes nothing; see docs/architecture.md. */
#ifndef ITAUBA_H
#define ITAUBA_H
#include "itauba/core.h"
#include "itauba/signal.h"
#include "itauba/analysis.h"
#include "itauba/unmix.h"
#include "itauba/kalman.h"
#include "itauba/uncertainty.h"
#include "itauba/bayes.h"
#endif
