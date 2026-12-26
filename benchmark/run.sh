#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
classes=$(mktemp -d)
J="${JAVA_HOME:-/opt/homebrew/opt/openjdk@21}/bin"
"$J/javac" -d "$classes" src/main/java/lab/{Model,Matrix,Transformer}.java benchmark/Shakespeare.java
"$J/java" -Xmx512m -cp "$classes" lab.Shakespeare "$@"
