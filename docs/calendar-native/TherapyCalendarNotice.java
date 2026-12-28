package com.verifyd.therapy.calls;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import com.verifyd.therapy.MainActivity;
import com.verifyd.therapy.R;
import java.util.Map;

/** Non-call, non-emergency reminder presentation. Enroll only through the
 * separate authenticated, opted-in, session-bound calendar registry. */
public final class TherapyCalendarNotice {
    private static final String CHANNEL = "therapy-calendar";
    private TherapyCalendarNotice() {}
    public static void prepare(Context c) {
        if (Build.VERSION.SDK_INT < 26) return;
        NotificationManager m=c.getSystemService(NotificationManager.class);
        NotificationChannel ch=new NotificationChannel(CHANNEL,"Therapy calendar",NotificationManager.IMPORTANCE_DEFAULT);
        ch.setDescription("Assignment availability and appointment reminders");
        ch.setLockscreenVisibility(Notification.VISIBILITY_PRIVATE);
        m.createNotificationChannel(ch); // Existing OS/user channel choices remain.
    }
    public static void clear(Context c) {
        if(Build.VERSION.SDK_INT<26)return;
        NotificationManager m=c.getSystemService(NotificationManager.class);
        for(android.service.notification.StatusBarNotification n:m.getActiveNotifications())
            if(CHANNEL.equals(n.getNotification().getChannelId()))m.cancel(n.getTag(),n.getId());
    }
    public static void present(Context c, Map<String,String> data) {
        if (Build.VERSION.SDK_INT < 26 || !"therapy_calendar_notice".equals(data.get("type"))) return;
        String key=data.get("key"),kind=data.get("notice"), expiry=data.get("expires_at");
        if (key==null || !key.matches("[0-9a-f]{64}") || expiry==null) return;
        long deadline;
        try { deadline=Long.parseLong(expiry); } catch (NumberFormatException e) { return; }
        long now=System.currentTimeMillis()/1000L;
        if (deadline<=now || deadline>now+900) return;
        String body;
        if ("assignment".equals(kind)) body="An assignment is ready. Open Therapy to view it.";
        else if ("appointment".equals(kind)) body="You have an appointment reminder. Open Therapy to view it.";
        else return;
        if (Build.VERSION.SDK_INT>=33 && c.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED) return;
        prepare(c);
        NotificationManager m=c.getSystemService(NotificationManager.class);
        if (!m.areNotificationsEnabled()) return;
        Intent i=new Intent(c,MainActivity.class).setAction(Intent.ACTION_VIEW)
                .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP|Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent open=PendingIntent.getActivity(c,0,i,PendingIntent.FLAG_IMMUTABLE|PendingIntent.FLAG_UPDATE_CURRENT);
        Notification publicVersion=new Notification.Builder(c,CHANNEL)
                .setSmallIcon(R.drawable.ic_stat_call).setContentTitle("VeriFYD Therapy")
                .setContentText("You have a calendar update.").setVisibility(Notification.VISIBILITY_PUBLIC).build();
        Notification n=new Notification.Builder(c,CHANNEL)
                .setSmallIcon(R.drawable.ic_stat_call).setContentTitle("VeriFYD Therapy")
                .setContentText(body).setCategory(Notification.CATEGORY_REMINDER)
                .setVisibility(Notification.VISIBILITY_PRIVATE).setPublicVersion(publicVersion)
                .setOnlyAlertOnce(true).setAutoCancel(true).setContentIntent(open)
                .setTimeoutAfter((deadline-now)*1000L).build();
        try { m.notify(key,1,n); } catch (SecurityException ignored) { /* User controls permission. */ }
    }
}
