#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
J="${JAVA_HOME:-/opt/homebrew/opt/openjdk@21}/bin"
d=$(mktemp -d)
"$J/javac" -d "$d" src/main/java/lab/{Model,Transformer,Matrix}.java benchmark/{Books,Shakespeare}.java
"$J/java" -Xmx512m -cp "$d" lab.Books "$@"
