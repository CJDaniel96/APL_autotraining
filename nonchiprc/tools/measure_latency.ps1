param(
    [string]$AoiSource,
    [string]$TxtRoot,
    [string]$ReportPath
)

$ErrorActionPreference = 'Stop'
$programRoot = Split-Path -Parent $PSScriptRoot
$config = Get-Content -LiteralPath (Join-Path $programRoot 'config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]::IsNullOrWhiteSpace([string]$config.data_root) -or -not [IO.Path]::IsPathRooted([string]$config.data_root)) {
    throw 'config\deployment.json: data_root must be an absolute path.'
}
$root = Join-Path ([IO.Path]::GetFullPath([string]$config.data_root)) 'engine'
if (-not $AoiSource) { $AoiSource = [string]$config.aoi_source }
if (-not $TxtRoot) { $TxtRoot = [string]$config.txt_export.output_root }
if (-not [IO.Path]::IsPathRooted($AoiSource)) { $AoiSource = Join-Path $root $AoiSource }
if (-not [IO.Path]::IsPathRooted($TxtRoot)) { $TxtRoot = Join-Path $root $TxtRoot }
$AoiSource = [IO.Path]::GetFullPath($AoiSource).TrimEnd('\')
$TxtRoot = [IO.Path]::GetFullPath($TxtRoot).TrimEnd('\')
if (-not (Test-Path -LiteralPath $AoiSource -PathType Container)) {
    throw "AOI source does not exist: $AoiSource"
}
New-Item -ItemType Directory -Path $TxtRoot -Force | Out-Null
if (-not $ReportPath) {
    $ReportPath = Join-Path $root ("reports\latency\latency_{0}.csv" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
}
$ReportPath = [IO.Path]::GetFullPath($ReportPath)
New-Item -ItemType Directory -Path (Split-Path -Parent $ReportPath) -Force | Out-Null

$script:boards = @{}
$script:watcherErrors = 0
$script:dirty = $false
$script:reported = 0
$script:lastProgress = 0
$script:lastWrite = Get-Date

function Get-Board($guid) {
    if (-not $script:boards.ContainsKey($guid)) {
        $script:boards[$guid] = [ordered]@{
            Guid = $guid
            LastImage = $null
            Xml = $null
            Txt = $null
            ImageEvents = 0
        }
    }
    return $script:boards[$guid]
}

function Write-Report {
    $rows = @(
        foreach ($board in $script:boards.Values) {
            if ($null -eq $board.Txt) { continue }
            $status = 'MEASURED'
            if ($script:watcherErrors) { $status = 'WATCHER_ERROR' }
            elseif ($null -eq $board.LastImage) { $status = 'NO_IMAGE_EVENT' }
            elseif ($null -eq $board.Xml) { $status = 'NO_XML_EVENT' }
            elseif ($board.LastImage -gt $board.Txt) { $status = 'IMAGE_AFTER_RESULT' }
            elseif ($board.Xml -gt $board.Txt) { $status = 'XML_AFTER_RESULT' }
            $imageSeconds = ''
            $xmlSeconds = ''
            $lastSource = $null
            if ($null -ne $board.LastImage) {
                $imageSeconds = [math]::Round(($board.Txt - $board.LastImage).TotalSeconds, 3)
                $lastSource = $board.LastImage
            }
            if ($null -ne $board.Xml) {
                $xmlSeconds = [math]::Round(($board.Txt - $board.Xml).TotalSeconds, 3)
                if ($null -eq $lastSource -or $board.Xml -gt $lastSource) { $lastSource = $board.Xml }
            }
            $lastSourceSeconds = if ($null -ne $lastSource) {
                [math]::Round(($board.Txt - $lastSource).TotalSeconds, 3)
            } else { '' }
            [pscustomobject]@{
                guid = $board.Guid
                status = $status
                last_image_event = if ($null -ne $board.LastImage) { $board.LastImage.ToString('o') } else { '' }
                xml_event = if ($null -ne $board.Xml) { $board.Xml.ToString('o') } else { '' }
                txt_ready_event = $board.Txt.ToString('o')
                last_image_to_txt_seconds = $imageSeconds
                xml_to_txt_seconds = $xmlSeconds
                last_source_event = if ($null -ne $lastSource) { $lastSource.ToString('o') } else { '' }
                last_source_to_txt_seconds = $lastSourceSeconds
                image_events = $board.ImageEvents
                watcher_errors = $script:watcherErrors
            }
        }
    )
    if ($rows.Count) {
        $rows | Sort-Object guid | Export-Csv -LiteralPath $ReportPath -NoTypeInformation -Encoding UTF8
    }
    $script:reported = $rows.Count
    $script:dirty = $false
    $script:lastWrite = Get-Date
}

$sourceWatcher = New-Object IO.FileSystemWatcher $AoiSource
$sourceWatcher.IncludeSubdirectories = $true
$sourceWatcher.NotifyFilter = [IO.NotifyFilters]'FileName, DirectoryName, LastWrite, Size, CreationTime'
$sourceWatcher.InternalBufferSize = 65536
$txtWatcher = New-Object IO.FileSystemWatcher $TxtRoot
$txtWatcher.IncludeSubdirectories = $false
$txtWatcher.NotifyFilter = [IO.NotifyFilters]'DirectoryName, FileName'
$txtWatcher.InternalBufferSize = 65536
$prefix = 'aoi_latency_' + $PID + '_' + [guid]::NewGuid().ToString('N')
$subscriptions = @()
try {
    foreach ($eventName in @('Created', 'Changed', 'Renamed', 'Error')) {
        $subscriptions += Register-ObjectEvent -InputObject $sourceWatcher -EventName $eventName -SourceIdentifier ($prefix + '_source_' + $eventName)
    }
    foreach ($eventName in @('Created', 'Renamed', 'Error')) {
        $subscriptions += Register-ObjectEvent -InputObject $txtWatcher -EventName $eventName -SourceIdentifier ($prefix + '_txt_' + $eventName)
    }
    $sourceWatcher.EnableRaisingEvents = $true
    $txtWatcher.EnableRaisingEvents = $true
    Write-Host "Monitoring AOI: $AoiSource"
    Write-Host "Monitoring TXT: $TxtRoot"
    Write-Host "CSV report: $ReportPath"
    Write-Host 'Start copying boards now. Stop this window with Ctrl+C after the final TXT appears.'
    while ($true) {
        $item = Wait-Event -Timeout 1
        if ($null -ne $item) {
            try {
                $sourceId = [string]$item.SourceIdentifier
                if ($sourceId.StartsWith($prefix, [StringComparison]::Ordinal)) {
                    if ($sourceId.EndsWith('_Error')) {
                        $script:watcherErrors++
                        $script:dirty = $true
                        Write-Warning 'File watcher lost events; this measurement is incomplete.'
                    }
                    else {
                        $path = [string]$item.SourceEventArgs.FullPath
                        $at = [datetime]$item.TimeGenerated
                        if ($sourceId.Contains('_source_')) {
                            $extension = [IO.Path]::GetExtension($path).ToLowerInvariant()
                            if ($extension -in @('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.xml')) {
                                $guid = [IO.Path]::GetFileName([IO.Path]::GetDirectoryName($path))
                                $parsed = [guid]::Empty
                                if ([guid]::TryParse($guid, [ref]$parsed)) {
                                    $board = Get-Board $guid
                                    if ($extension -eq '.xml') {
                                        if ($null -eq $board.Xml -or $at -gt $board.Xml) { $board.Xml = $at }
                                    }
                                    else {
                                        if ($null -eq $board.LastImage -or $at -gt $board.LastImage) { $board.LastImage = $at }
                                        $board.ImageEvents++
                                    }
                                    $script:dirty = $true
                                }
                            }
                        }
                        elseif ($sourceId.Contains('_txt_') -and
                                [string]::Equals([IO.Path]::GetDirectoryName($path), $TxtRoot, [StringComparison]::OrdinalIgnoreCase)) {
                            $guid = [IO.Path]::GetFileName($path)
                            $parsed = [guid]::Empty
                            if ([guid]::TryParse($guid, [ref]$parsed) -and (Test-Path -LiteralPath $path -PathType Container)) {
                                $board = Get-Board $guid
                                if ($null -eq $board.Txt -or $at -lt $board.Txt) { $board.Txt = $at }
                                $script:dirty = $true
                            }
                        }
                    }
                }
            }
            finally { Remove-Event -EventIdentifier $item.EventIdentifier }
        }
        if ($script:dirty -and ((Get-Date) - $script:lastWrite).TotalSeconds -ge 1) {
            Write-Report
            if ($script:reported -ge ($script:lastProgress + 10)) {
                Write-Host ("Recorded TXT results: {0}" -f $script:reported)
                $script:lastProgress = 10 * [math]::Floor($script:reported / 10)
            }
        }
    }
}
finally {
    $sourceWatcher.EnableRaisingEvents = $false
    $txtWatcher.EnableRaisingEvents = $false
    foreach ($subscription in $subscriptions) {
        Unregister-Event -SubscriptionId $subscription.Id -ErrorAction SilentlyContinue
    }
    $sourceWatcher.Dispose()
    $txtWatcher.Dispose()
    if ($script:dirty) { Write-Report }
    Write-Host "Final CSV: $ReportPath"
}
