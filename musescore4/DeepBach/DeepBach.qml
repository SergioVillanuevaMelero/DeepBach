//=============================================================================
//  DeepBach plugin for MuseScore 4 (tested target: MuseScore 4.4+, Qt 6)
//
//  Port of deepBachMuseScore.qml (MuseScore 2/3). Differences:
//  * dialog instead of dock (MuseScore 4 has no dock plugins)
//  * no writeScore()/readScore() (removed in MuseScore 4): the notes are read
//    with a Cursor, sent as JSON to /compose_json and written back with a
//    Cursor, so the result lands in the open score and can be undone.
//
//  Needs musescore_flask_server.py running (default http://localhost:5000/).
//  The score must have four single-voice staves: Soprano, Alto, Tenor, Bass.
//=============================================================================
import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15
import MuseScore 3.0

MuseScore {
    id: plugin
    version: "2.0"
    title: "DeepBach"
    description: "Regenerate the selected region of a four-voice chorale, or compose one from scratch, with DeepBach."
    categoryCode: "composing-arranging-tools"
    pluginType: "dialog"
    requiresScore: true
    width: 360
    height: 340

    readonly property int numVoices: 4
    property bool busy: false

    onRun: {
        log("Select a region in the SATB staves and press Compose, " +
            "or select nothing to compose a new chorale.")
    }

    // ------------------------------------------------------------------ UI
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        Label {
            text: "DeepBach"
            font.pointSize: 18
            font.bold: true
        }
        Label { text: "Server address" }
        TextField {
            id: serverAddressInput
            Layout.fillWidth: true
            text: "http://localhost:5000/"
            selectByMouse: true
        }
        RowLayout {
            Button {
                text: "Test connection"
                enabled: !plugin.busy
                onClicked: testConnection()
            }
            Button {
                text: plugin.busy ? "Composing..." : "Compose"
                enabled: !plugin.busy
                highlighted: true
                onClicked: compose()
            }
        }
        ScrollView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            TextArea {
                id: statusArea
                readOnly: true
                wrapMode: TextEdit.Wrap
                font.pointSize: 10
            }
        }
    }

    // ------------------------------------------------------------- helpers
    function log(text) {
        var lines = statusArea.text.length ? statusArea.text.split("\n") : []
        lines.push("- " + text)
        if (lines.length > 30)
            lines.splice(0, lines.length - 30)
        statusArea.text = lines.join("\n")
        console.log("DeepBach: " + text)
    }

    function serverUrl(path) {
        var base = serverAddressInput.text.trim()
        if (base.charAt(base.length - 1) !== "/")
            base += "/"
        return base + path
    }

    function sendRequest(method, path, body, onDone) {
        var xhr = new XMLHttpRequest()
        xhr.open(method, serverUrl(path))
        xhr.onreadystatechange = function() {
            if (xhr.readyState === XMLHttpRequest.DONE)
                onDone(xhr.status, xhr.responseText)
        }
        if (body !== null) {
            xhr.setRequestHeader("Content-Type", "application/json")
            xhr.send(JSON.stringify(body))
        } else {
            xhr.send()
        }
    }

    function gcd(a, b) {
        while (b) { var t = b; b = a % b; a = t }
        return a
    }

    // Set the cursor's input duration from a length in MuseScore ticks.
    function setDurationTicks(cursor, ticks) {
        var whole = division * 4
        var g = gcd(ticks, whole)
        cursor.setDuration(ticks / g, whole / g)
    }

    function scoreEndTick() {
        return curScore.lastSegment ? curScore.lastSegment.tick : 0
    }

    function timeSignature() {
        try {
            var ts = curScore.firstMeasure.timesigActual
            return { numerator: ts.numerator, denominator: ts.denominator }
        } catch (e) {
            return { numerator: 4, denominator: 4 }
        }
    }

    function segmentHasFermata(segment) {
        var annotations = segment.annotations
        if (!annotations)
            return false
        for (var i = 0; i < annotations.length; i++) {
            if (annotations[i].type === Element.FERMATA)
                return true
        }
        return false
    }

    // Read voice 1 of one staff as a list of
    // {tick, duration, pitch|null, tpc|null, fermata}. Tied notes are merged.
    function readStaff(staffIdx, endTick) {
        var cursor = curScore.newCursor()
        cursor.staffIdx = staffIdx
        cursor.voice = 0
        cursor.rewind(Cursor.SCORE_START)
        var events = []
        while (cursor.segment) {
            var el = cursor.element
            if (el && (el.type === Element.CHORD || el.type === Element.REST)) {
                var tick = cursor.tick
                var prev = events.length ? events[events.length - 1] : null
                var isTiedContinuation = false
                var ev = { tick: tick, duration: 0, pitch: null, tpc: null,
                           fermata: segmentHasFermata(cursor.segment) }
                if (el.type === Element.CHORD) {
                    var note = el.notes[el.notes.length - 1] // top note
                    ev.pitch = note.pitch
                    ev.tpc = note.tpc
                    isTiedContinuation = note.tieBack && prev && prev.pitch === note.pitch
                }
                if (prev)
                    prev.duration = tick - prev.tick
                if (isTiedContinuation)
                    prev.fermata = prev.fermata || ev.fermata
                else
                    events.push(ev)
            }
            cursor.next()
        }
        if (events.length) {
            var last = events[events.length - 1]
            last.duration = endTick - last.tick
        }
        return events
    }

    // The original event (in MuseScore ticks) that strictly contains tick.
    function eventSpanning(events, tick) {
        for (var i = 0; i < events.length; i++) {
            var e = events[i]
            if (e.tick < tick && tick < e.tick + e.duration)
                return e
        }
        return null
    }

    // ------------------------------------------------------------- actions
    function testConnection() {
        log("Contacting " + serverUrl("models") + " ...")
        sendRequest("GET", "models", null, function(status, text) {
            if (status === 200)
                log("Server OK, models: " + text.replace(/\s+/g, " "))
            else
                log("Cannot reach the server (HTTP " + status + "). Is musescore_flask_server.py running?")
        })
    }

    function compose() {
        if (!curScore) {
            log("Open a score first.")
            return
        }
        if (curScore.nstaves < numVoices) {
            log("The score needs " + numVoices + " staves (S, A, T, B), it has " + curScore.nstaves + ".")
            return
        }

        var endOfScore = scoreEndTick()
        var ts = timeSignature()
        var voices = []
        for (var s = 0; s < numVoices; s++)
            voices.push(readStaff(s, endOfScore))

        var body = {
            division: division,
            score_end_tick: endOfScore,
            time_signature: ts.numerator + "/" + ts.denominator,
            voices: voices
        }

        var sel = curScore.selection
        if (sel && sel.isRange) {
            body.start_tick = sel.startSegment.tick
            body.end_tick = sel.endSegment ? sel.endSegment.tick : endOfScore
            body.start_staff = sel.startStaff
            body.end_staff = sel.endStaff  // exclusive
            log("Regenerating staves " + (sel.startStaff + 1) + "-" +
                Math.min(sel.endStaff, numVoices) + ", ticks " +
                body.start_tick + "-" + body.end_tick + " ...")
        } else {
            log("No range selected: composing a new chorale from scratch ...")
        }

        busy = true
        sendRequest("POST", "compose_json", body, function(status, text) {
            busy = false
            var result
            try {
                result = JSON.parse(text)
            } catch (e) {
                log("Server error (HTTP " + status + "). See the server console.")
                return
            }
            if (status !== 200) {
                log("Server refused: " + (result.error || text))
                return
            }
            applyResult(result, voices, ts)
        })
    }

    function applyResult(result, originalVoices, ts) {
        var ticksPerStep = division / result.steps_per_quarter
        var regionStart = result.start * ticksPerStep
        var regionEnd = result.end * ticksPerStep

        curScore.startCmd()

        // make room when a new chorale is longer than the score
        var missing = regionEnd - scoreEndTick()
        if (missing > 0) {
            var measureTicks = ts.numerator * division * 4 / ts.denominator
            curScore.appendMeasures(Math.ceil(missing / measureTicks))
        }

        for (var v = result.start_voice; v < result.end_voice; v++) {
            var generated = result.voices[String(v)]
            if (!generated)
                continue
            var original = originalVoices[v]

            // Write from the start of the note under regionStart to the end
            // of the note under regionEnd, so the cursor always starts and
            // stops on a note boundary of this staff. The parts outside the
            // region keep their original pitch.
            var items = []
            var writeFrom = regionStart
            var before = eventSpanning(original, regionStart)
            if (before) {
                writeFrom = before.tick
                items.push({ pitch: before.pitch, ticks: regionStart - before.tick })
            }
            for (var i = 0; i < generated.length; i++) {
                items.push({ pitch: generated[i].pitch,
                             ticks: generated[i].duration * ticksPerStep })
            }
            var after = eventSpanning(original, regionEnd)
            if (after)
                items.push({ pitch: after.pitch,
                             ticks: after.tick + after.duration - regionEnd })

            var cursor = curScore.newCursor()
            cursor.staffIdx = v
            cursor.voice = 0
            cursor.rewindToTick(writeFrom)
            for (var k = 0; k < items.length; k++) {
                if (items[k].ticks <= 0)
                    continue
                setDurationTicks(cursor, items[k].ticks)
                if (items[k].pitch === null || items[k].pitch === undefined)
                    cursor.addRest()
                else
                    cursor.addNote(items[k].pitch, false)
            }
        }

        curScore.endCmd()
        log("Done. Use Undo (Ctrl+Z) to go back.")
    }
}
