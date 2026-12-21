import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION = PROJECT_ROOT / "scripts/run-windows-release-test.ps1"
POWERSHELL = shutil.which("pwsh")


@unittest.skipUnless(POWERSHELL, "PowerShell is not installed")
class WindowsReleaseQualificationTest(unittest.TestCase):
    @staticmethod
    def _powershell(script: str, *arguments: str) -> str:
        result = subprocess.run(
            [
                POWERSHELL,
                "-NoProfile",
                "-NonInteractive",
                "-CommandWithArgs",
                script,
                *arguments,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return result.stdout.strip()

    @classmethod
    def setUpClass(cls):
        # Parse the release script once. Each scenario executes the actual
        # statements in a fresh session with its own inputs and temp files.
        extract = r"""
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $args[0], [ref]$tokens, [ref]$errors
)
if ($errors.Count -ne 0) { throw ($errors | ForEach-Object Message) }
function Find-ReleaseStatement([scriptblock]$predicate) {
    $node = $ast.Find($predicate, $true)
    if ($null -eq $node) { throw "AST node was not found: $predicate" }
    return $node
}
$default = Find-ReleaseStatement { param($n)
    $n -is [System.Management.Automation.Language.IfStatementAst] -and
        $n.Extent.Text.Contains('$EvidenceReport')
}
$smoke = Find-ReleaseStatement { param($n)
    $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
        $n.Left.Extent.Text -eq '$SmokeEvidenceReport'
}
$cleanup = Find-ReleaseStatement { param($n)
    $n -is [System.Management.Automation.Language.TryStatementAst] -and $null -ne $n.Finally
}
$writer = Find-ReleaseStatement { param($n)
    $n -is [System.Management.Automation.Language.PipelineAst] -and
        $n.Extent.Text.StartsWith('$Evidence | ConvertTo-Json')
}
$reader = Find-ReleaseStatement { param($n)
    $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
        $n.Left.Extent.Text -eq '$SmokeEvidence'
}
@{
    default = $default.Extent.Text
    smoke = $smoke.Extent.Text
    cleanup = $cleanup.Finally.Extent.Text
    writer = $writer.Extent.Text
    reader = $reader.Extent.Text
} | ConvertTo-Json -Compress
"""
        cls.blocks = json.loads(cls._powershell(extract, str(QUALIFICATION)))

    def test_default_and_intermediate_reports_are_per_run(self):
        harness = rf"""
$ProjectRoot = $args[0]
$paths = foreach ($TestId in 'run-a', 'run-b') {{
    $EvidenceReport = $null
    {self.blocks["default"]}
    $EvidenceDirectory = Split-Path $EvidenceReport
    New-Item -ItemType Directory -Force $EvidenceDirectory | Out-Null
    Set-Content $EvidenceReport $TestId
    {self.blocks["smoke"]}
    @{{ report = $EvidenceReport; smoke = $SmokeEvidenceReport }}
}}
$TestId = 'run-a'
$EvidenceReport = Join-Path $ProjectRoot 'explicit.json'
{self.blocks["default"]}
@{{
    runs = $paths
    first = (Get-Content $paths[0].report -Raw).Trim()
    explicit = $EvidenceReport
}} | ConvertTo-Json -Depth 3 -Compress
"""
        with TemporaryDirectory() as directory:
            result = json.loads(self._powershell(harness, directory))
        first, second = result["runs"]
        self.assertNotEqual(first["report"], second["report"])
        self.assertNotEqual(first["smoke"], second["smoke"])
        for run, test_id in ((first, "run-a"), (second, "run-b")):
            self.assertTrue(run["report"].endswith(f"release-evidence-{test_id}.json"))
            self.assertTrue(
                run["smoke"].endswith(f"installed-smoke-evidence-{test_id}.json")
            )
        self.assertEqual(result["first"], "run-a")
        self.assertEqual(result["explicit"], str(Path(directory) / "explicit.json"))

    def test_cleanup_force_stop_outcomes(self):
        harness = rf"""
$WarningPreference = 'SilentlyContinue'
class FakeProcess {{
    [bool]$HasExited = $false
    [void]WaitForExit([int]$Milliseconds) {{}}
}}
function Stop-Process {{
    param($InputObject, [switch]$Force)
    $script:StopCalls++
    if ($script:ForceExits) {{ $InputObject.HasExited = $true }}
}}
$results = foreach ($forceExits in $true, $false) {{
    $script:StopCalls = 0
    $ReadyFile = Join-Path $args[0] "ready-$forceExits"
    $StopFile = Join-Path $args[0] "stop-$forceExits"
    Set-Content $ReadyFile ready
    $Fixture = [FakeProcess]::new()
    & {self.blocks["cleanup"]}
    @{{
        stopped = $StopCalls
        exited = $Fixture.HasExited
        stop = Test-Path $StopFile
        ready = Test-Path $ReadyFile
    }}
}}
ConvertTo-Json -InputObject $results -Compress
"""
        with TemporaryDirectory() as directory:
            results = json.loads(self._powershell(harness, directory))
        self.assertEqual(
            results,
            [
                {"stopped": 1, "exited": True, "stop": False, "ready": False},
                {"stopped": 1, "exited": False, "stop": True, "ready": False},
            ],
        )

    def test_unicode_report_survives_legacy_powershell_encoding_defaults(self):
        text = "Выпуск 日本語"
        harness = rf"""
function Set-Content {{
    [CmdletBinding()]
    param(
        [Parameter(Position=0)]$Path,
        [Parameter(ValueFromPipeline=$true)]$Value,
        [string]$Encoding = 'ascii'
    )
    process {{ Microsoft.PowerShell.Management\Set-Content -Path $Path -Value $Value -Encoding $Encoding }}
}}
function Get-Content {{
    param($Path, [switch]$Raw, [string]$Encoding = 'ascii')
    Microsoft.PowerShell.Management\Get-Content -Path $Path -Raw:$Raw -Encoding $Encoding
}}
$TemporaryReport = $args[0]
$Evidence = @{{ profile = 'test'; executable_signer_subject = '{text}' }}
{self.blocks["writer"]}
$SmokeEvidenceReport = $TemporaryReport
{self.blocks["reader"]}
$SmokeEvidence | ConvertTo-Json -Compress
"""
        with TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            actual = json.loads(self._powershell(harness, str(report_path)))
            self.assertEqual(actual["executable_signer_subject"], text)
            self.assertEqual(
                json.loads(report_path.read_text(encoding="utf-8-sig")), actual
            )


if __name__ == "__main__":
    unittest.main()
