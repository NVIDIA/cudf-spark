# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Jython tests for the Maven resolution in dist/build/package-parallel-worlds.py.

A fake replaces the subprocess module, so Maven does not run: the fake records each Maven
command, reads the generated POM, and performs its dependency:get executions.

Usage: jython -B test_package_parallel_worlds_maven.py [unittest args]
"""

from __future__ import print_function

import ast
import os
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET


SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "build", "package-parallel-worlds.py")
GET_GOAL = "org.apache.maven.plugins:maven-dependency-plugin:2.10:get"
REPOSITORIES = [
    ("snapshots", "https://repo.example/snapshots"),
    ("central", "https://repo.example/central"),
]
REMOTE_REPOSITORIES = ",".join(
    "%s::default::%s" % repository for repository in REPOSITORIES)
REPO_LOCAL_OPTION = "-Dmaven.repo.local="
VERSION = "1.0-SNAPSHOT"
SHIMS = ["spark411", "spark353"]


def load_definitions(namespace):
    """Run the imports and functions of the script, but not its main section."""
    with open(SCRIPT) as source:
        tree = ast.parse(source.read(), SCRIPT)
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    exec(compile(tree, SCRIPT, "exec"), namespace)


def write_file(path, contents):
    if not os.path.isdir(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
    with open(path, "w") as output:
        output.write(contents)


def read_file(path):
    with open(path) as source:
        return source.read()


def configuration(element):
    if element is None:
        return {}
    return dict((child.tag, child.text) for child in element)


def goals_in_phase(pom_path, phase):
    """Return (goal, configuration) for each execution that `mvn <phase>` runs, in order."""
    goals = []
    for plugin in ET.parse(pom_path).getroot().findall("build/plugins/plugin"):
        plugin_id = ":".join(
            plugin.findtext(tag) for tag in ("groupId", "artifactId", "version"))
        plugin_configuration = configuration(plugin.find("configuration"))
        execution_ids = set()
        for execution in plugin.findall("executions/execution"):
            execution_id = execution.findtext("id")
            if execution_id in execution_ids:
                raise AssertionError("duplicate execution id %s" % execution_id)
            execution_ids.add(execution_id)
            if execution.findtext("phase") != phase:
                continue
            for goal in execution.findall("goals/goal"):
                merged = dict(plugin_configuration)
                merged.update(configuration(execution.find("configuration")))
                goals.append(("%s:%s" % (plugin_id, goal.text), merged))
    return goals


class FakeMaven(object):
    """Replaces the subprocess module of the script under test."""

    def __init__(self):
        self.runs = []

    def call(self, cmd, cwd=None):
        pom_path = cmd[cmd.index("-f") + 1]
        repository = [arg[len(REPO_LOCAL_OPTION):] for arg in cmd
                      if arg.startswith(REPO_LOCAL_OPTION)][0]
        goals = goals_in_phase(pom_path, cmd[-1])
        self.runs.append((list(cmd), cwd, goals))
        for goal, config in goals:
            if goal == GET_GOAL:
                self.get(config, repository)
        return 0

    def get(self, config, repository):
        file_name = "-".join(
            part for part in (config["artifactId"], config["version"], config.get("classifier"))
            if part) + "." + config["packaging"]
        path = os.path.join(*([repository] + config["groupId"].split(".") + [
            config["artifactId"], config["version"], file_name]))
        write_file(path, "resolved")
        if config.get("destination"):
            shutil.copy(path, config["destination"])


class FakeLayout(object):
    def getId(self):
        return "default"


class FakeRepository(object):
    def __init__(self, repository_id, url):
        self.repository_id = repository_id
        self.url = url

    def getId(self):
        return self.repository_id

    def getLayout(self):
        return FakeLayout()

    def getUrl(self):
        return self.url


class FakeMavenProject(object):
    def getRemoteArtifactRepositories(self):
        return [FakeRepository(*repository) for repository in REPOSITORIES]


class FakeProject(object):
    def __init__(self, maven_home):
        self.maven_home = maven_home

    def getProperty(self, name):
        if name == "maven.home":
            return self.maven_home
        raise KeyError(name)

    def getReference(self, name):
        if name == "maven.project":
            return FakeMavenProject()
        raise KeyError(name)


class MavenResolutionTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.maven_cmd_line_args = os.environ.get("MAVEN_CMD_LINE_ARGS")
        self.settings = os.path.join(self.root, "settings.xml")
        os.environ["MAVEN_CMD_LINE_ARGS"] = "-s %s -U package" % self.settings
        self.maven_home = os.path.join(self.root, "maven")
        self.project_dir = os.path.join(self.root, "project")
        self.build_dir = os.path.join(self.root, "dist-target")
        self.deps_dir = os.path.join(self.build_dir, "deps")
        os.makedirs(self.deps_dir)
        self.repository = os.path.join(self.root, "repository")
        self.maven = FakeMaven()
        self.script = {
            "project": FakeProject(self.maven_home),
            "self": self,
            "art_url": None,
            "jenkins_settings": os.path.join(self.root, "jenkins-settings.xml"),
            "project_basedir": self.project_dir,
            "project_build_dir": self.build_dir,
            "deps_dir": self.deps_dir,
            "maven_repository": self.repository,
            "project_version": VERSION,
            "scala_version": "2.13",
        }
        load_definitions(self.script)
        self.script["subprocess"] = self.maven

    def tearDown(self):
        if self.maven_cmd_line_args is None:
            del os.environ["MAVEN_CMD_LINE_ARGS"]
        else:
            os.environ["MAVEN_CMD_LINE_ARGS"] = self.maven_cmd_line_args
        shutil.rmtree(self.root)

    def build_module_jar(self, art, classifier):
        write_file(os.path.join(
            self.project_dir, art, "target", classifier,
            "cudf-spark-%s_2.13-%s-%s.jar" % (art, VERSION, classifier)), "built")

    def module_get(self, art, classifier):
        return (GET_GOAL, {
            "groupId": "com.nvidia",
            "artifactId": "cudf-spark-%s_2.13" % art,
            "version": VERSION,
            "classifier": classifier,
            "packaging": "jar",
            "transitive": "false",
            "remoteRepositories": REMOTE_REPOSITORIES,
            "destination": self.deps_dir,
        })

    def maven_run(self, goals):
        pom_path = os.path.join(self.build_dir, "maven-get", "pom.xml")
        cmd = [
            os.path.join(self.maven_home, "bin", "mvn"), "-s", self.settings, "-U",
            "-B", "-f", pom_path, REPO_LOCAL_OPTION + self.repository, "validate"]
        return (cmd, self.build_dir, goals)

    def staged_contents(self, arts):
        return dict(
            ((art, classifier), read_file(self.script["staged_artifact"](art, classifier)))
            for art in arts for classifier in SHIMS)

    def test_resolves_unbuilt_module_jars_of_all_shims_in_one_run(self):
        self.build_module_jar("sql-plugin-api", "spark411")

        self.script["stage_artifacts"](["sql-plugin-api", "aggregator"], SHIMS)

        self.assertEqual([self.maven_run([
            self.module_get("aggregator", "spark411"),
            self.module_get("sql-plugin-api", "spark353"),
            self.module_get("aggregator", "spark353"),
        ])], self.maven.runs)
        self.assertEqual({
            ("sql-plugin-api", "spark411"): "built",
            ("aggregator", "spark411"): "resolved",
            ("sql-plugin-api", "spark353"): "resolved",
            ("aggregator", "spark353"): "resolved",
        }, self.staged_contents(["sql-plugin-api", "aggregator"]))

    def test_copies_built_module_jars_without_maven(self):
        for classifier in SHIMS:
            self.build_module_jar("aggregator", classifier)

        self.script["stage_artifacts"](["aggregator"], SHIMS)

        self.assertEqual([], self.maven.runs)
        self.assertEqual({
            ("aggregator", "spark411"): "built",
            ("aggregator", "spark353"): "built",
        }, self.staged_contents(["aggregator"]))

    def test_resolves_external_jar_without_classifier_into_local_repository(self):
        ensure_external_artifact = self.script["ensure_external_artifact"]

        path = ensure_external_artifact("org.apache.spark", "spark-sql_2.13", "4.1.1")

        self.assertEqual(os.path.join(
            self.repository, "org", "apache", "spark", "spark-sql_2.13", "4.1.1",
            "spark-sql_2.13-4.1.1.jar"), path)
        self.assertEqual("resolved", read_file(path))
        self.assertEqual([self.maven_run([(GET_GOAL, {
            "groupId": "org.apache.spark",
            "artifactId": "spark-sql_2.13",
            "version": "4.1.1",
            "packaging": "jar",
            "transitive": "false",
            "remoteRepositories": REMOTE_REPOSITORIES,
        })])], self.maven.runs)

        self.assertEqual(path, ensure_external_artifact(
            "org.apache.spark", "spark-sql_2.13", "4.1.1"))
        self.assertEqual(1, len(self.maven.runs))


if __name__ == "__main__":
    unittest.main()
