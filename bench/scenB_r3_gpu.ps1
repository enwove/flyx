# scenB_r3_gpu.ps1 - Scenario B R3 GPU lock/queue helper (Commander Ask #1)
# BANNED: ad-hoc Remove-Item gpu.lock / hardcoded Set-Content gpu.queue.
# REQUIRED: all GPU acquisition/release via this helper.
param(
  [ValidateSet('acquire','release','queue-add','queue-remove','status')]
  [string]$Action = 'status',
  [string]$LockPath = 'C:\Users\SEAL\orca-build\gpu.lock',
  [string]$QueuePath = 'C:\Users\SEAL\orca-build\gpu.queue',
  [string]$Owner = 'plan-redesign-scenB-300k'
)
$ErrorActionPreference = 'Stop'
function IsoTs { (Get-Date).ToString('yyyy-MM-ddTHH:mm:ss') }
$tag = "$Owner $(IsoTs) PID $PID"
switch ($Action) {
  'acquire' {
    try {
      $fs = [IO.File]::Open($LockPath, 'CreateNew', 'Write', 'None')
      $sw = New-Object IO.StreamWriter($fs)
      $sw.Write($tag)
      $sw.Close(); $fs.Close()
      Write-Output "ACQUIRED $tag"
    } catch [IO.IOException] {
      $holder = ''
      try { $holder = Get-Content -LiteralPath $LockPath -Raw } catch {}
      Write-Output "LOCKED-BY $holder"
      exit 2
    }
  }
  'release' {
    $cur = ''
    try { $cur = Get-Content -LiteralPath $LockPath -Raw } catch { Write-Output 'NO-LOCK'; exit 0 }
    if ($cur.StartsWith($Owner)) {
      Remove-Item -LiteralPath $LockPath -Force
      Write-Output "RELEASED $tag"
    } else {
      Write-Output "NOT-OWNER holder=$cur"
      exit 3
    }
  }
  'queue-add' {
    $utf8 = [Text.UTF8Encoding]::new($false)
    for ($attempt = 0; $attempt -lt 200; $attempt++) {
      try {
        $fs = [IO.File]::Open($QueuePath, 'OpenOrCreate', 'ReadWrite', 'None')
      } catch [IO.IOException] {
        Start-Sleep -Milliseconds 25
        continue
      }
      try {
        $sr = New-Object IO.StreamReader($fs, $utf8, $true, 1024, $true)
        try { $txt = $sr.ReadToEnd() } finally { $sr.Dispose() }
        $lines = @($txt -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' })
        if ($lines -notcontains $Owner) { $lines += $Owner }
        $bytes = $utf8.GetBytes(($lines -join "`n") + "`n")
        $fs.Position = 0
        $fs.Write($bytes, 0, $bytes.Length)
        $fs.SetLength($bytes.Length)
        $fs.Flush()
        Write-Output "QUEUED $Owner"
        return
      } finally { $fs.Dispose() }
    }
    throw "Timed out editing $QueuePath"
  }
  'queue-remove' {
    if (!(Test-Path -LiteralPath $QueuePath)) { Write-Output 'NO-QUEUE'; exit 0 }
    $utf8 = [Text.UTF8Encoding]::new($false)
    for ($attempt = 0; $attempt -lt 200; $attempt++) {
      try {
        $fs = [IO.File]::Open($QueuePath, 'Open', 'ReadWrite', 'None')
      } catch [IO.IOException] {
        Start-Sleep -Milliseconds 25
        continue
      }
      try {
        $sr = New-Object IO.StreamReader($fs, $utf8, $true, 1024, $true)
        try { $txt = $sr.ReadToEnd() } finally { $sr.Dispose() }
        $lines = @($txt -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' -and $_ -ne $Owner })
        $outStr = if ($lines.Count -gt 0) { ($lines -join "`n") + "`n" } else { '' }
        $bytes = $utf8.GetBytes($outStr)
        $fs.Position = 0
        $fs.Write($bytes, 0, $bytes.Length)
        $fs.SetLength($bytes.Length)
        $fs.Flush()
        Write-Output "DEQUEUED $Owner"
        return
      } finally { $fs.Dispose() }
    }
    throw "Timed out editing $QueuePath"
  }
  'status' {
    $l = ''; try { $l = Get-Content -LiteralPath $LockPath -Raw } catch { $l = '(no lock)' }
    $q = ''; try { $q = Get-Content -LiteralPath $QueuePath -Raw } catch { $q = '(no queue)' }
    Write-Output "lock=$l"
    Write-Output "queue=$q"
  }
}
