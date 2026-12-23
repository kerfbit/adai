' The BrightScript half of the Roku test runner (TD-609). run_brs_tests.js loads this file, every file in
' roku-metrics-app/source/logic/, the generated fixtures file and one *_test.brs, and runs them with brs-cli.
'
' A test file defines testSuite(), returning an array of { name, run } (other fields are allowed; a test reads
' its own entry as t.test). Each run(t) records failures through assertEqual()/assertTrue(). Results are printed
' as TAP: "ok N - name" or "not ok N - name" with "#" lines for the failures, then "1..N". The runner fails the
' run on any "not ok", a crash (no plan line), or a suite with no tests.

sub Main()
    suite = testSuite()
    if suite = invalid then suite = []
    if suite.count() = 0
        print "# no tests in this suite"
        print "1..0"
        return
    end if
    n = 0
    for each entry in suite
        n = n + 1
        t = { failures: [], test: entry }
        entry.run(t)
        if t.failures.count() = 0
            print "ok " + n.toStr() + " - " + entry.name
        else
            print "not ok " + n.toStr() + " - " + entry.name
            for each f in t.failures
                print "#   " + f
            end for
        end if
    end for
    print "1.." + n.toStr()
end sub

' Compares as JSON, the same rules as tests/fixtures/metrics_dashboard/load_fixtures.js: invalid and a missing
' key are the same, object keys ignore case, numbers match within a relative 1e-6.
sub assertEqual(t as object, actual as dynamic, expected as dynamic, label as string)
    diff = harnessDifference(actual, expected, "")
    if diff <> invalid
        t.failures.push(label + ": " + diff + " (expected " + harnessDescribe(expected) + ", got " + harnessDescribe(actual) + ")")
    end if
end sub

sub assertTrue(t as object, condition as boolean, label as string)
    if not condition then t.failures.push(label)
end sub

function harnessKind(v as dynamic) as string
    k = type(v)
    if k = "Invalid" or k = "roInvalid" or k = "<uninitialized>" then return "null"
    if k = "Boolean" or k = "roBoolean" then return "bool"
    if k = "Integer" or k = "roInt" or k = "roInteger" or k = "Float" or k = "roFloat" or k = "Double" or k = "roDouble" or k = "LongInteger" or k = "roLongInteger" then return "number"
    if k = "String" or k = "roString" then return "string"
    if k = "roArray" or k = "roList" then return "array"
    if k = "roAssociativeArray" then return "object"
    return k
end function

function harnessDifference(a as dynamic, e as dynamic, at as string) as dynamic
    ka = harnessKind(a)
    ke = harnessKind(e)
    where = at
    if where = "" then where = "value"
    if ka = "number" and ke = "number"
        scale = Abs(e)
        if scale < 1 then scale = 1
        if Abs(a - e) <= 0.000001 * scale then return invalid
        return where + ": " + harnessDescribe(a) + " != " + harnessDescribe(e)
    end if
    if ka <> ke then return where + ": " + harnessDescribe(a) + " != " + harnessDescribe(e)
    if ka = "null" then return invalid
    if ka = "array"
        if a.count() <> e.count() then return where + ": length " + a.count().toStr() + " != " + e.count().toStr()
        for i = 0 to a.count() - 1
            d = harnessDifference(a[i], e[i], at + "[" + i.toStr() + "]")
            if d <> invalid then return d
        end for
        return invalid
    end if
    if ka = "object"
        la = harnessLowerKeys(a)
        le = harnessLowerKeys(e)
        keys = {}
        for each k in la
            keys[k] = true
        end for
        for each k in le
            keys[k] = true
        end for
        for each k in keys
            child = k
            if at <> "" then child = at + "." + k
            d = harnessDifference(la[k], le[k], child)
            if d <> invalid then return d
        end for
        return invalid
    end if
    if ka = "string" or ka = "bool"
        if a = e then return invalid
        return where + ": " + harnessDescribe(a) + " != " + harnessDescribe(e)
    end if
    return where + ": can't compare a " + ka
end function

function harnessLowerKeys(o as object) as object
    out = {}
    for each k in o
        out[LCase(k)] = o[k]
    end for
    return out
end function

function harnessDescribe(v as dynamic) as string
    k = harnessKind(v)
    if k = "null" then return "null"
    if k = "bool"
        if v then return "true"
        return "false"
    end if
    if k = "number" then return v.toStr()
    if k = "string" then return Chr(34) + v + Chr(34)
    if k = "array" or k = "object" then return FormatJson(v)
    return "<" + k + ">"
end function
